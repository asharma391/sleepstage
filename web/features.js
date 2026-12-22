// Same maths as sleepstage/features.py. tests/test_parity.py checks the two agree.
const FS = 100, EPOCH = 3000, WIN = 200, HOP = 100, FRAMES = 29, BINS = 60;
const DB_MIN = -20, DB_RANGE = 90;

const hann = Float64Array.from({ length: WIN }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / WIN));
const hannPower = hann.reduce((s, w) => s + w * w, 0);
const cos = Float64Array.from({ length: WIN }, (_, i) => Math.cos((2 * Math.PI * i) / WIN));
const sin = Float64Array.from({ length: WIN }, (_, i) => Math.sin((2 * Math.PI * i) / WIN));

// numpy rounds halves to even
function roundEven(v) {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
}

/** Microvolts for one whole recording -> Uint8Array (epochs * 29 * 60). */
export function spectrogram(signal) {
  const n = Math.floor(signal.length / EPOCH);
  const out = new Uint8Array(n * FRAMES * BINS);
  const frame = new Float64Array(WIN);
  let o = 0;
  for (let e = 0; e < n; e++) {
    for (let f = 0; f < FRAMES; f++) {
      const start = e * EPOCH + f * HOP;
      let mean = 0;
      for (let i = 0; i < WIN; i++) mean += signal[start + i];
      mean /= WIN;
      for (let i = 0; i < WIN; i++) frame[i] = (signal[start + i] - mean) * hann[i];
      for (let k = 1; k <= BINS; k++) {
        let re = 0, im = 0;
        for (let i = 0, j = 0; i < WIN; i++) {
          re += frame[i] * cos[j];
          im -= frame[i] * sin[j];
          j += k;
          if (j >= WIN) j -= WIN;
        }
        const db = 10 * Math.log10((re * re + im * im) / hannPower + 1e-6);
        out[o++] = Math.min(255, Math.max(0, roundEven(((db - DB_MIN) * 255) / DB_RANGE)));
      }
    }
  }
  return out;
}

/** Z-score each frequency over the night. */
export function normalise(s) {
  const rows = s.length / BINS, mean = new Float64Array(BINS), sq = new Float64Array(BINS);
  for (let i = 0; i < s.length; i++) mean[i % BINS] += s[i];
  for (let k = 0; k < BINS; k++) mean[k] /= rows;
  for (let i = 0; i < s.length; i++) sq[i % BINS] += (s[i] - mean[i % BINS]) ** 2;
  const out = new Float32Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = (s[i] - mean[i % BINS]) / (Math.sqrt(sq[i % BINS] / rows) + 1e-3);
  return out;
}
export { FS, EPOCH, FRAMES, BINS };
