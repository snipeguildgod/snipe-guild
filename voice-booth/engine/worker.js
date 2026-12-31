// Voice engine: Kyutai Pocket TTS (CC BY 4.0, INT8 ONNX export by KevinAHM) on onnxruntime-web.
// Hot loops use plain indexes, not for-of or [a, b] = ..., which some iPhone versions of Safari miscompile.
// Adapted from pocket-tts-js (MIT, (c) 2026 vlapky). Everything runs on the viewer's device.
import * as ort from "./ort.wasm.min.mjs?v=4";
import { SentencePieceTokenizer } from "./tokenizer.js?v=4";
import { parseNpyFloat32 } from "./binary.js?v=4";
import { resample, clarity, pitch, level } from "./sound.js?v=4";

const MODEL = new URL("../model/", import.meta.url).href;
const CACHE = "voice-booth-v1";
let B, tok, bos, S = {}, loadedBytes = 0, totalBytes = 0, stop = false, voice = null;
const post = (m, t) => self.postMessage(m, t || []);
const T = (type, data, dims) => new ort.Tensor(type, data, dims);

async function part(name) {
  const url = new URL(name, MODEL).href;
  let cache = null;
  try { cache = await caches.open(CACHE); const hit = await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer()); } catch { cache = null; }
  let err;
  for (let tries = 0; tries < 3; tries++) {
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error("download failed (" + r.status + ")");
      const got = [], rd = r.body.getReader(); let n = 0;
      for (;;) { const { done, value } = await rd.read(); if (done) break; got.push(value); n += value.length; post({ type: "load", done: loadedBytes + n, total: totalBytes }); }
      const buf = new Uint8Array(n); n = 0; for (const g of got) { buf.set(g, n); n += g.length; }
      if (cache) try { await cache.put(url, new Response(buf)); } catch { /* storage full: download again next time */ }
      return buf;
    } catch (e) { err = e; await new Promise(r => setTimeout(r, 800 * (tries + 1))); }
  }
  throw err;
}
async function file(key) {
  const f = B.files[key], out = new Uint8Array(f.size);
  let at = 0;
  for (const p of f.parts) {
    const b = await part(p);
    out.set(b, at); at += b.length; loadedBytes += b.length;
    post({ type: "load", done: loadedBytes, total: totalBytes });
  }
  return f.patch ? applyPatch(out, f.patch) : out;
}
// Rebuilds the main network with a shorter memory (560 steps, not 1000), which nearly halves what each step copies.
function applyPatch(src, ops) {
  const parts = ops.map(o => typeof o === "string" ? Uint8Array.from(atob(o), c => c.charCodeAt(0)) : src.subarray(o[0], o[1]));
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0)); let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}
const session = async key => S[key] ||= await ort.InferenceSession.create(await file(key), { executionProviders: ["wasm"], graphOptimizationLevel: "all", enableCpuMemArena: false, enableMemPattern: false });

let ready = null, based = null;
const base = () => based ||= (async () => {
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 2, 4) : 1;
  const r = await fetch(MODEL + "bundle.json");
  if (!r.ok) throw new Error("The voice engine could not be reached.");
  B = await r.json();
  ort.env.wasm.wasmPaths = { mjs: new URL("./ort-wasm-simd-threaded.mjs", import.meta.url).href, wasm: new URL(B.wasm || "../engine/ort-wasm-simd-threaded.wasm", MODEL).href };
})().catch(e => { based = null; throw e; });
const init = () => ready ||= (async () => {
  await base();
  const need = ["tokenizer", "bos", "text", "main", "flow", "decoder"];
  totalBytes = need.reduce((a, k) => a + B.files[k].size, 0); loadedBytes = 0;
  tok = SentencePieceTokenizer.fromBytes(await file("tokenizer"));
  bos = parseNpyFloat32((await file("bos")).buffer);
  for (const k of need.slice(2)) await session(k);
})().catch(e => { ready = null; throw e; });

function freshState(manifest) {
  const st = {};
  for (let i = 0; i < manifest.length; i++) {
    const e = manifest[i];
    const n = e.shape.reduce((a, b) => a * b, 1);
    const d = e.dtype === "int64" ? new BigInt64Array(n) : e.dtype === "bool" ? new Uint8Array(n) : new Float32Array(n);
    if (e.dtype === "float32" && e.fill === "nan") d.fill(NaN);
    if (e.dtype === "float32" && e.fill === "ones") d.fill(1);
    st[e.input_name] = T(e.dtype, d, e.shape);
  }
  return st;
}
const advance = (st, out, manifest) => { for (let i = 0; i < manifest.length; i++) st[manifest[i].input_name] = out[manifest[i].output_name]; };

// The recording becomes a small voice print. It is read in 4-second windows (2 of them overlap), because
// doing it in one go needs about 800 MB, which phones refuse. The page runs this in a worker of its own.
const CLEANER = "https://cdn.jsdelivr.net/npm/@lofcz/deepfilternet-web@0.1.0/dist/index.js";
// Background noise is what ruins a clone most: the engine copies it as part of the voice. DeepFilterNet3 (MIT/Apache) takes it out.
async function clean(audio) {
  if (clarity(audio) >= 38) return { audio, cleaned: false };
  try {
    post({ type: "clean" });
    const { DeepFilter } = await import(CLEANER), df = await DeepFilter.create(), L = df.frameLength, a = resample(audio, 24000, 48000), out = new Float32Array(Math.ceil(a.length / L) * L);
    for (let i = 0; i < out.length; i += L) { const x = new Float32Array(L); x.set(a.subarray(i, i + L)); out.set(df.process(x), i); }
    df.destroy();
    return { audio: level(resample(out, 48000, 24000), 0.09, 0.95), cleaned: true };
  } catch (e) { console.warn("noise cleanup failed: " + (e?.stack || e)); return { audio, cleaned: false }; }
}
async function encode(audio) {
  await base();
  totalBytes = B.files.encoder.size; loadedBytes = 0;
  const enc = await session("encoder"), F = B.samples_per_frame, D = B.conditioning_dim, N = Math.floor(audio.length / F), step = 25, out = new Float32Array(N * D);
  for (let i = 0; i < N; i += step) {
    const c = Math.min(i, step), a = audio.slice((i - c) * F, Math.min(N, i + step) * F);
    const o = (await enc.run({ audio: T("float32", a, [1, 1, a.length]) }))[enc.outputNames[0]];
    out.set(o.data.subarray(c * D), i * D);
    post({ type: "learn", part: Math.min(1, (i + step) / N) });
  }
  return out;
}
async function useVoice(id, print) {
  await init();
  if (voice?.id === id) return;
  const D = B.conditioning_dim, all = new Float32Array(bos.data.length + print.length);
  all.set(bos.data); all.set(print, bos.data.length);
  const st = freshState(B.flow_lm_state_manifest);
  const out = await S.main.run({ sequence: T("float32", new Float32Array(0), [1, 0, B.latent_dim]), text_embeddings: T("float32", all, [1, all.length / D, D]), ...st });
  advance(st, out, B.flow_lm_state_manifest);
  voice = { id, st, used: all.length / D };
}

// Splits after each match. (Look-behind patterns would stop older iPhones from loading this file.)
function cutAfter(s, re) { const out = []; let at = 0; for (const m of s.matchAll(re)) { const e = m.index + m[0].length; out.push(s.slice(at, e).trim()); at = e; } out.push(s.slice(at)); return out.filter(Boolean); }
function chunksOf(text) {
  const max = B.max_token_per_chunk, out = [];
  const size = s => tok.encodeIds(s).length;
  for (const para of text.split(/\n+/)) {
    const clean = para.replace(/\s+/g, " ").trim();
    if (!clean) continue;
    let cur = "";
    const push = () => { if (cur) out.push({ text: cur, gap: 0.22 }); cur = ""; };
    // Sentences first; a sentence that is too long breaks at commas, then between words.
    const pieces = cutAfter(clean, /[.!?…]["'”’)]*\s+/g).flatMap(s => size(s) <= max ? [s] : cutAfter(s, /[,;:—]\s+/g).flatMap(c => size(c) <= max ? [c] : c.split(" ")));
    for (const p of pieces) {
      const joined = cur ? cur + " " + p : p;
      if (size(joined) > max) { push(); cur = p; } else cur = joined;
    }
    push();
    if (out.length) out[out.length - 1].gap = 0.55;
  }
  return out.map(c => {
    let t = c.text[0].toUpperCase() + c.text.slice(1);
    if (/[\p{L}\p{N}]$/u.test(t)) t += ".";
    return { ...c, text: t, after: t.split(" ").length <= 4 ? 3 : 1 };
  });
}

// Says one line. Returns null if stopped.
async function line1(c, { temperature, steps }, tick) {
  const L = B.latent_dim, D = B.conditioning_dim, st = { ...voice.st }, ids = tok.encodeIds(c.text), audio = [];
  const noText = T("float32", new Float32Array(0), [1, 0, D]), noSeq = T("float32", new Float32Array(0), [1, 0, L]);
  let emb = (await S.text.run({ token_ids: T("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]) }))[S.text.outputNames[0]];
  if (emb.dims.length === 2) emb = T("float32", new Float32Array(emb.data), [1, ...emb.dims]);
  advance(st, await S.main.run({ sequence: noSeq, text_embeddings: emb, ...st }), B.flow_lm_state_manifest);
  const maxFrames = Math.min(B.cache_len - voice.used - ids.length - 2, Math.ceil(c.text.length * 1.3 + 25)), guess = c.text.length * 0.85 + 6;
  let cur = T("float32", new Float32Array(L).fill(NaN), [1, 1, L]), end = -1, pending = [], dec = freshState(B.mimi_state_manifest);
  for (let f = 0; f < maxFrames; f++) {
    if (stop) return null;
    const out = await S.main.run({ sequence: cur, text_embeddings: noText, ...st });
    if (end < 0 && out.eos_logit.data[0] > -4) end = f;
    const last = (end >= 0 && f >= end + c.after) || f === maxFrames - 1;
    const x = new Float32Array(L), sd = Math.sqrt(temperature);
    for (let i = 0; i < L; i++) { let z; do z = Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); while (Math.abs(z) > 2.5); x[i] = z * sd; } // no wild draws: they are heard as glitches
    for (let k = 0; k < steps; k++) {
      const dir = (await S.flow.run({ c: out.conditioning, s: T("float32", new Float32Array([k / steps]), [1, 1]), t: T("float32", new Float32Array([(k + 1) / steps]), [1, 1]), x: T("float32", x.slice(), [1, L]) })).flow_dir.data;
      for (let i = 0; i < L; i++) x[i] += dir[i] / steps;
    }
    cur = T("float32", x, [1, 1, L]);
    advance(st, out, B.flow_lm_state_manifest);
    pending.push(x);
    if (last || pending.length === 12) {
      const lat = new Float32Array(pending.length * L);
      pending.forEach((p, i) => lat.set(p, i * L));
      const d = await S.decoder.run({ latent: T("float32", lat, [1, pending.length, L]), ...dec });
      advance(dec, d, B.mimi_state_manifest);
      audio.push(new Float32Array(d[S.decoder.outputNames[0]].data));
      pending = [];
      tick(Math.min(0.97, f / guess));
      await new Promise(r => setTimeout(r));
    }
    if (last) break;
  }
  return { audio: join(audio), ended: end >= 0 };
}
function join(list) { const all = new Float32Array(list.reduce((n, a) => n + a.length, 0)); let at = 0; for (let i = 0; i < list.length; i++) { all.set(list[i], at); at += list[i].length; } return all; }
// How wrong a line sounds: pitch away from the speaker's own, odd speed, or never finishing. Under 1 is fine.
function fault(t, text, hz) {
  const p = pitch(t.audio), off = hz && p ? Math.abs(12 * Math.log2(p / hz)) : hz ? 2 : 0, rate = text.length / (t.audio.length / B.sample_rate);
  const odd = text.length < 15 ? 0 : rate < 9 ? (9 - rate) / 2 : rate > 24 ? (rate - 24) / 3 : 0;
  return Math.max(0, off / 2) + odd + (t.ended ? 0 : 3);
}
async function speak(text, p) {
  stop = false;
  const list = chunksOf(text), audio = [], letters = list.reduce((a, c) => a + c.text.length, 0);
  if (!list.length) throw new Error("Type some words first.");
  let done = 0, redone = 0;
  for (const c of list) {
    let best = null;
    for (let go = 0; go < (p.tries || 3); go++) {
      const t = await line1(c, p, f => post({ type: "speak", again: go > 0, part: Math.min(0.99, (done + c.text.length * f) / letters) }));
      if (!t) return null;
      t.bad = fault(t, c.text, p.hz);
      if (!best || t.bad < best.bad) best = t;
      if (best.bad < 1) break;
      redone++;
    }
    done += c.text.length;
    const a = level(best.audio, 0.13, 0.95), n = Math.min(240, a.length >> 1); // same loudness on every line, soft edges
    for (let i = 0; i < n; i++) { a[i] *= i / n; a[a.length - 1 - i] *= i / n; }
    audio.push(a);
    if (c !== list[list.length - 1]) audio.push(new Float32Array(Math.round(c.gap * B.sample_rate)));
  }
  return { audio: join(audio), redone, lines: list.length };
}

const jobs = { init, async encode(p) { const c = await clean(p.audio); return { print: await encode(c.audio), hz: pitch(c.audio), audio: c.audio, cleaned: c.cleaned }; }, async speak(p) { await useVoice(p.id, p.print); return speak(p.text, p); } };
let line = Promise.resolve();
self.onmessage = ({ data: { id, job, payload } }) => {
  if (job === "stop") { stop = true; return; }
  line = line.then(async () => {
    try { const r = await jobs[job](payload); post({ id, ok: r ?? null }, [r?.audio?.buffer, r?.print?.buffer].filter(Boolean)); }
    catch (e) { console.error("voice engine, " + job + ": " + (e?.stack || e)); post({ id, broke: e instanceof TypeError, error: typeof e === "number" ? "this phone ran out of memory" : String(e?.message || e) }); }
  });
};
