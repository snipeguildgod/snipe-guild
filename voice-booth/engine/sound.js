// Sound helpers shared by the page and the worker.
// Windowed-sinc resampling, so nothing depends on the phone's own rate conversion.
export function resample(a, from, to = 24000) {
  if (from === to) return a;
  const k = to / from, cut = Math.min(1, k) * 0.95, W = Math.ceil(12 / cut), out = new Float32Array(Math.floor(a.length * k));
  for (let i = 0; i < out.length; i++) {
    const t = i / k, m = Math.floor(t); let s = 0, g = 0;
    for (let j = Math.max(0, m - W + 1); j <= Math.min(a.length - 1, m + W); j++) {
      const x = t - j, y = Math.PI * x * cut, w = (x ? Math.sin(y) / y : 1) * (0.5 + 0.5 * Math.cos(Math.PI * x / (W + 1)));
      s += a[j] * w; g += w;
    }
    out[i] = s / g;
  }
  return out;
}
// How far the voice sits above the background, in dB: loud frames against the quietest ones.
export function clarity(a, sr = 24000) {
  const w = sr / 50, e = [];
  for (let i = 0; i + w <= a.length; i += w) { let s = 0; for (let k = i; k < i + w; k++) s += a[k] * a[k]; e.push(Math.sqrt(s / w)); }
  if (e.length < 10) return 0;
  e.sort((x, y) => x - y);
  return 20 * Math.log10(e[Math.floor(e.length * 0.85)] / Math.max(e[Math.floor(e.length * 0.04)], 1e-5));
}
// Typical pitch of the voice in Hz (0 if there is no clear voice).
export function pitch(src, sr = 24000) {
  const h = 3, a = new Float32Array(Math.floor(src.length / h)); sr /= h;
  for (let i = 0; i < a.length; i++) a[i] = (src[i * h] + src[i * h + 1] + src[i * h + 2]) / h;
  const W = Math.round(sr * 0.05), lo = Math.floor(sr / 400), hi = Math.floor(sr / 65), got = []; let all = 0;
  for (let i = 0; i < a.length; i++) all += a[i] * a[i];
  all = Math.sqrt(all / a.length) * 0.6;
  for (let i = 0; i + W < a.length; i += Math.round(sr * 0.025)) {
    let e = 0; for (let k = 0; k < W; k++) e += a[i + k] ** 2;
    if (Math.sqrt(e / W) < all) continue;
    let best = 0, at = 0;
    for (let l = lo; l <= hi; l++) { let c = 0; for (let k = 0; k < W - l; k++) c += a[i + k] * a[i + k + l]; c = c / e * W / (W - l); if (c > best) { best = c; at = l; } }
    if (best > 0.6) got.push(sr / at);
  }
  got.sort((x, y) => x - y);
  return got.length > 3 ? got[got.length >> 1] : 0;
}
export function level(a, rms, ceil) {
  let s = 0, p = 0, n = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i], v = Math.abs(x); if (v > 0.004) { s += x * x; n++; } if (v > p) p = v; }
  if (!n) return a;
  const g = Math.min(rms / Math.sqrt(s / n), ceil / p);
  return a.map(x => x * g);
}
