/* Whisper transcription worker for Voice2JSON & SRT Studio.
   Runs as a module Web Worker so the @xenova/transformers library load,
   the Whisper model download and every ONNX inference step happen OFF the
   page's main thread — the UI stays responsive during transcription.

   Protocol (main thread -> worker):
     { type: "preload" }  — warm up the library + model in the background
     { type: "transcribe", samples: Float32Array (16kHz mono), language: "bn",
       startChunk: n }    — language is an ISO 639-1 code, never a name;
                            null/absent means বাংলা: the model is
                            tanvir-voice2json/whisper-small-bn-onnx, a
                            Bengali model with NO auto-detect, so "bn" is
                            always passed to the model. startChunk is
                            optional: chunks before it were transcribed
                            in an earlier session (their segments live in
                            the History entry) and are skipped, so a
                            resumed job continues where it stopped.
   Protocol (worker -> main thread):
     { type: "progress", stage: "loading" }
     { type: "ready" }  — model fully loaded (posted after a preload, and
                          again when a transcribe job finds the model loaded)
     { type: "preload-error", message }
     { type: "progress", stage: "download", file: "…", pct: 1..99 | null,
       loadedBytes, totalBytes }  — pct is byte-weighted over THIS
       session only: a file that is already fully in the cache at first
       sight (loaded == total) counts in neither the numerator nor the
       denominator, so loadedBytes/totalBytes are the bytes actually
       downloading now out of the bytes that actually had to download
       now. With a real download pending the bar runs 1% → 99% and the
       "ready" message announces the finished 100%; when nothing needs
       downloading, no download progress event is posted at all — the
       worker goes straight to "ready". That silence is guaranteed
       structurally: before the pipeline is built, the worker checks
       Cache Storage itself, and when every model file is already
       cached the progress callback is muted for the whole load, so a
       byte read out of the cache can never be reported as a download.
       pct is null until the ONNX
       weights start (no honest total before that).
     { type: "progress", stage: "transcribe", chunk: n, total: N, pct: 0..100 }
     { type: "segments", segments: [{start, end, text}], chunk, total, pct, duration }
     { type: "done", duration }
     { type: "error", message }
   Cancelling is done by the main thread terminating this worker. */
"use strict";

var TF_URLS = [
  "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/transformers.min.js",
  "https://unpkg.com/@xenova/transformers@2.17.2/dist/transformers.min.js"
];
var TF_WASM_BASE = "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/";

var modPromise = null;
var transcriberPromise = null;
var fullyCachedAtStart = false;

/* The exact files transformers.js requests for the model — the same
   list the main thread's cache check uses. Resolves true only when
   EVERY one of them is verifiably present in Cache Storage before the
   pipeline is built; false when any file is missing, and false (never
   an error) when the cache cannot be inspected from the worker — in
   that case the per-file session byte accounting in the progress
   callback decides what counts as a download, exactly as before. */
var MODEL_ID_MARK = "whisper-small-bn-onnx";
var MODEL_FILES = [
  "config.json",
  "generation_config.json",
  "preprocessor_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "onnx/encoder_model_quantized.onnx",
  "onnx/decoder_model_merged_quantized.onnx"
];
function checkModelFullyCached() {
  if (typeof caches === "undefined" || !caches) return Promise.resolve(false);
  return caches.keys().then(function (names) {
    var jobs = names.map(function (name) {
      return caches.open(name).then(function (cache) {
        return cache.keys();
      }).then(function (reqs) {
        var found = {};
        (reqs || []).forEach(function (r) {
          if (!r || !r.url || r.url.indexOf(MODEL_ID_MARK) === -1) return;
          var path = r.url.split("?")[0];
          MODEL_FILES.forEach(function (f) {
            if (path.slice(-(f.length + 1)) === "/" + f) found[f] = true;
          });
        });
        return MODEL_FILES.every(function (f) { return found[f] === true; });
      }).catch(function () { return false; });
    });
    return Promise.all(jobs).then(function (res) {
      return res.indexOf(true) !== -1;
    });
  }).catch(function () { return false; });
}

function loadModule() {
  if (modPromise) return modPromise;
  var attempt = function (idx) {
    return import(TF_URLS[idx]).catch(function (err) {
      if (idx + 1 < TF_URLS.length) return attempt(idx + 1);
      throw err;
    });
  };
  modPromise = attempt(0).then(function (mod) {
    if (!mod || typeof mod.pipeline !== "function") {
      throw new Error("module loaded without a pipeline export");
    }
    try {
      // Models always come from the Hugging Face hub (never a local path),
      // and the ONNX WASM binaries load from the same CDN folder as the lib.
      mod.env.allowLocalModels = false;
      mod.env.useBrowserCache = true;
      if (mod.env.backends && mod.env.backends.onnx && mod.env.backends.onnx.wasm) {
        mod.env.backends.onnx.wasm.wasmPaths = TF_WASM_BASE;
        // Single-threaded WASM: keeps working in Android WebView and other
        // contexts without SharedArrayBuffer / cross-origin isolation.
        mod.env.backends.onnx.wasm.numThreads = 1;
      }
    } catch (e) { /* env tweaks are best-effort */ }
    return mod;
  }).catch(function (err) {
    modPromise = null; // allow a later retry
    throw new Error("Whisper library could not be loaded — check your internet connection and try again.");
  });
  return modPromise;
}

function getTranscriber() {
  if (transcriberPromise) return transcriberPromise;
  /* Session-based byte progress. transformers.js reports, for every
     model file, how many bytes have arrived (loaded) out of that file's
     real size (total). Only the bytes downloading in THIS session count:
     the first time a file is seen with byte counts, its loaded value is
     remembered as the baseline, and a file already fully cached at that
     first sight (loaded == total) is excluded from BOTH sides of the
     totals. So the bar honestly runs 1% → 99% over just the bytes still
     to fetch (e.g. only the 195 MB decoder after an interrupted first
     download), loadedBytes/totalBytes say exactly how much came down
     this time out of how much had to, and when nothing is left to
     download no progress event is posted at all — "ready" follows
     directly. (The old all-files accounting restarted near 70% on every
     refresh, because the tiny cached config files counted as done while
     the big weights had not even started.) */
  var fileBytes = {}; // file -> { loaded, total, firstLoaded, judged, cached }
  var weightsSeen = false; // an ONNX weight file (the bulk of the bytes) has started
  function overallProgress() {
    var loaded = 0, total = 0;
    Object.keys(fileBytes).forEach(function (k) {
      var f = fileBytes[k];
      if (f.cached) return; // fully cached at first sight: counts neither side
      var t = f.total - f.firstLoaded;
      if (t > 0) {
        total += t;
        loaded += Math.max(0, Math.min(f.loaded - f.firstLoaded, t));
      }
    });
    if (total <= 0) return null;
    return { pct: (loaded / total) * 100, loaded: loaded, total: total };
  }
  transcriberPromise = loadModule().then(function (mod) {
    // Before the pipeline is built, find out whether this load has
    // anything to download at all. If every model file is already in
    // the browser cache, the pipeline build reads them out of the
    // cache and NOT ONE byte comes down the network — so the progress
    // callback below stays completely silent for the whole load (no
    // download event of any kind, not even pct: null) and "ready"
    // alone announces the finished load.
    return checkModelFullyCached().then(function (fullyCached) {
      fullyCachedAtStart = fullyCached;
      return mod;
    });
  }).then(function (mod) {
    // Bengali Whisper small model (~278 MB) hosted on Hugging Face —
    // replaces the old Xenova/whisper-tiny. Its leftover cache entries
    // are deleted by the main thread (purgeOldTinyCache) on startup.
    return mod.pipeline("automatic-speech-recognition", "tanvir-voice2json/whisper-small-bn-onnx", {
      progress_callback: function (data) {
        if (!data || !data.file) return;
        // Fully cached load: bytes read out of the cache are NOT a
        // download — never report them as one.
        if (fullyCachedAtStart) return;
        // The ONNX weights are almost all of the model's bytes, and the
        // small config/tokenizer files load BEFORE them. Until a weight
        // file has started there is no honest total yet, so no percentage
        // is reported (pct: null) — otherwise the bar would sit near 100%
        // on a few downloaded MB and crash back down when the weights
        // begin, which reads exactly like "the download restarted".
        if (/\.onnx($|\?)/.test(data.file)) weightsSeen = true;
        var entry = fileBytes[data.file];
        if (!entry) {
          entry = fileBytes[data.file] = { loaded: 0, total: 0, firstLoaded: 0, judged: false, cached: false };
        }
        if (data.status === "progress") {
          if (typeof data.total === "number" && data.total > 0) entry.total = data.total;
          if (typeof data.loaded === "number") {
            entry.loaded = data.loaded;
          } else if (entry.total > 0 && typeof data.progress === "number") {
            // Percentage-only event: derive the bytes from the known total.
            entry.loaded = (data.progress / 100) * entry.total;
          }
        } else if (data.status === "done") {
          if (entry.total > 0) entry.loaded = entry.total;
          else if (entry.loaded > 0) entry.total = entry.loaded;
        } else {
          return; // "initiate" and friends carry no byte counts yet
        }
        // First byte-bearing sight of this file fixes its session
        // baseline. A file already complete at that moment came straight
        // from the cache: nothing is downloading for it, so it posts no
        // progress event and counts in neither session total.
        if (!entry.judged && entry.total > 0) {
          entry.judged = true;
          entry.firstLoaded = entry.loaded;
          if (entry.loaded >= entry.total) entry.cached = true;
        }
        if (entry.cached) return;
        var base = data.file.split("/").pop();
        if (!weightsSeen) {
          self.postMessage({ type: "progress", stage: "download", file: base, pct: null });
          return;
        }
        var o = overallProgress();
        if (!o) return;
        self.postMessage({
          type: "progress", stage: "download",
          file: base,
          // Capped at 99: a bare byte ratio can touch 100 early while a
          // later file has not started yet. 100% is announced only by the
          // "ready" message, posted when the pipeline is fully built —
          // that is the moment the download is truly finished.
          pct: Math.min(99, o.pct), loadedBytes: o.loaded, totalBytes: o.total
        });
      }
    });
  }).catch(function (err) {
    transcriberPromise = null;
    throw err;
  });
  return transcriberPromise;
}

self.onmessage = function (ev) {
  var msg = ev.data || {};
  if (msg.type === "preload") {
    // Background warm-up when the app opens: load the library and download
    // the model now, so a later upload can start transcribing immediately.
    // Shares the same transcriber promise as a transcribe job, so an upload
    // that arrives mid-download simply queues behind this load.
    self.postMessage({ type: "progress", stage: "loading" });
    getTranscriber().then(function () {
      self.postMessage({ type: "ready" });
    }).catch(function (err) {
      self.postMessage({
        type: "preload-error",
        message: (err && err.message) ? err.message : String(err)
      });
    });
    return;
  }
  if (msg.type !== "transcribe") return;
  var samples = msg.samples;
  /* The language must reach Whisper as an ISO 639-1 code ("bn", "en", …).
     Normalize defensively here too: a full name ("bengali") or a BCP-47
     tag ("bn-BD") is reduced to its bare code, because with anything else
     the model ignores the selection and returns garbled English.
     A null/absent/invalid language falls back to "bn": this Bengali
     model has no auto-detect, so a language is always passed. */
  var rawLang = (msg.language == null) ? "" : String(msg.language).toLowerCase().split("-")[0];
  var language = /^[a-z]{2,3}$/.test(rawLang) ? rawLang : "bn";
  /* Resume support: chunks with an index below startChunk were already
     transcribed before the page was closed; their segments are saved in
     the History entry, so they are skipped here and the job continues
     from the first unfinished chunk. */
  var startChunk = (typeof msg.startChunk === "number" && isFinite(msg.startChunk) && msg.startChunk > 0)
    ? Math.floor(msg.startChunk) : 0;
  if (!samples || !samples.length) {
    self.postMessage({ type: "error", message: "No audio data was received." });
    return;
  }

  self.postMessage({ type: "progress", stage: "loading" });

  getTranscriber().then(function (asr) {
    self.postMessage({ type: "ready" });
    var RATE = 16000;
    var CHUNK = 15 * RATE; // 15-second chunks: progress reported after every chunk
    var total = Math.max(1, Math.ceil(samples.length / CHUNK));
    var duration = samples.length / RATE;
    var chain = Promise.resolve();

    function runChunk(idx) {
      return function () {
        if (idx < startChunk) return; // done in an earlier session — segments already saved in History
        var startSample = idx * CHUNK;
        var chunk = samples.slice(startSample, startSample + CHUNK);
        var chunkStart = startSample / RATE;
        self.postMessage({
          type: "progress", stage: "transcribe",
          chunk: idx + 1, total: total, pct: (idx / total) * 100
        });
        var asrOpts = {
          task: "transcribe",
          return_timestamps: true,
          language: language // always set — no auto-detect in this model
        };
        return asr(chunk, asrOpts).then(function (res) {
          var segs = [];
          if (res && res.chunks && res.chunks.length) {
            res.chunks.forEach(function (c) {
              var text = (c.text || "").trim();
              if (!text) return;
              var ts = c.timestamp || [0, null];
              var s = chunkStart + (ts[0] || 0);
              var e = (ts[1] != null) ? chunkStart + ts[1] : Math.min(duration, s + 3);
              segs.push({ start: s, end: Math.max(e, s + 0.1), text: text });
            });
          } else if (res && res.text && res.text.trim()) {
            segs.push({
              start: chunkStart,
              end: Math.min(duration, chunkStart + chunk.length / RATE),
              text: res.text.trim()
            });
          }
          self.postMessage({
            type: "segments", segments: segs,
            chunk: idx + 1, total: total,
            pct: ((idx + 1) / total) * 100, duration: duration
          });
        });
      };
    }

    for (var i = 0; i < total; i++) chain = chain.then(runChunk(i));
    return chain.then(function () { return duration; });
  }).then(function (duration) {
    self.postMessage({ type: "done", duration: duration });
  }).catch(function (err) {
    self.postMessage({
      type: "error",
      message: (err && err.message) ? err.message : String(err)
    });
  });
};
