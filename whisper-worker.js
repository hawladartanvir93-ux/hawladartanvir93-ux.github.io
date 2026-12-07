/* Whisper transcription worker for Voice2JSON & SRT Studio.
   Runs as a module Web Worker so the @xenova/transformers library load,
   the Whisper model download and every ONNX inference step happen OFF the
   page's main thread — the UI stays responsive during transcription.

   Protocol (main thread -> worker):
     { type: "preload" }  — warm up the library + model in the background
     { type: "transcribe", samples: Float32Array (16kHz mono), language: "bn" }
                          — language is an ISO 639-1 code, never a name;
                            null/absent means বাংলা: the model is
                            tanvir-voice2json/whisper-small-bn-onnx, a
                            Bengali model with NO auto-detect, so "bn" is
                            always passed to the model
   Protocol (worker -> main thread):
     { type: "progress", stage: "loading" }
     { type: "ready" }  — model fully loaded (posted after a preload, and
                          again when a transcribe job finds the model loaded)
     { type: "preload-error", message }
     { type: "progress", stage: "download", file: "…", pct: 0..99 | null,
       loadedBytes, totalBytes }  — pct is byte-weighted over all files:
       sum(bytes downloaded) / sum(bytes total), so cached files count as
       already downloaded; null until the ONNX weights start (no honest
       total before that), capped at 99 — the "ready" message is what
       announces the finished 100%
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
  /* Byte-weighted download progress. transformers.js reports, for every
     model file, how many bytes have actually arrived (loaded) out of that
     file's real size (total). The reported percentage is
     sum(loaded) / sum(total) across ALL files — never an average of
     per-file percentages. The old average jumped to ~72% instantly
     because the tiny config/tokenizer files (cached or a few KB) hit 100%
     at once while the ~278 MB of ONNX weights had barely started, and it
     restarted near 70% on every refresh for the same reason. With bytes,
     a file already in the browser cache reports loaded == total the
     moment it is read, so after a refresh those bytes count as already
     downloaded and the bar continues from the true remaining amount. */
  var fileBytes = {}; // file -> { loaded: bytes, total: bytes (0 = unknown yet) }
  var weightsSeen = false; // an ONNX weight file (the bulk of the bytes) has started
  function overallProgress() {
    var loaded = 0, total = 0;
    Object.keys(fileBytes).forEach(function (k) {
      var f = fileBytes[k];
      if (f.total > 0) {
        loaded += Math.min(f.loaded, f.total);
        total += f.total;
      }
    });
    if (total <= 0) return null;
    return { pct: (loaded / total) * 100, loaded: loaded, total: total };
  }
  transcriberPromise = loadModule().then(function (mod) {
    // Bengali Whisper small model (~278 MB) hosted on Hugging Face —
    // replaces the old Xenova/whisper-tiny. Its leftover cache entries
    // are deleted by the main thread (purgeOldTinyCache) on startup.
    return mod.pipeline("automatic-speech-recognition", "tanvir-voice2json/whisper-small-bn-onnx", {
      progress_callback: function (data) {
        if (!data || !data.file) return;
        // The ONNX weights are almost all of the model's bytes, and the
        // small config/tokenizer files load BEFORE them. Until a weight
        // file has started there is no honest total yet, so no percentage
        // is reported (pct: null) — otherwise the bar would sit near 100%
        // on a few downloaded MB and crash back down when the weights
        // begin, which reads exactly like "the download restarted".
        if (/\.onnx($|\?)/.test(data.file)) weightsSeen = true;
        var entry = fileBytes[data.file];
        if (!entry) entry = fileBytes[data.file] = { loaded: 0, total: 0 };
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
