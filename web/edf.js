// Reads one signal from an EDF file. Same layout rules as sleepstage/edf.py.
export function readEdf(buffer, wanted = "EEG Fpz-Cz") {
  const text = (a, n) => new TextDecoder("latin1").decode(new Uint8Array(buffer, a, n)).trim();
  if (buffer.byteLength < 512 || text(0, 8) !== "0") throw new Error("This isn't an EDF file.");
  const headerBytes = +text(184, 8), recordSeconds = +text(244, 8), ns = +text(252, 4);
  let records = +text(236, 8), pos = 256;
  const field = (w) => {
    const out = Array.from({ length: ns }, (_, i) => text(pos + i * w, w));
    pos += ns * w;
    return out;
  };
  const labels = field(16);
  field(80); field(8);
  const pmin = field(8), pmax = field(8), dmin = field(8), dmax = field(8);
  field(80);
  const nsamp = field(8).map(Number);
  let k = labels.indexOf(wanted);
  if (k < 0) k = labels.findIndex((l) => /fpz/i.test(l));
  if (k < 0) throw new Error(`No Fpz-Cz EEG channel. This file has: ${labels.join(", ")}.`);
  const fs = nsamp[k] / recordSeconds;
  if (fs !== 100) throw new Error(`The EEG channel is ${fs} Hz. The model needs 100 Hz.`);
  const perRecord = nsamp.reduce((a, b) => a + b, 0), offset = nsamp.slice(0, k).reduce((a, b) => a + b, 0);
  const available = Math.floor((buffer.byteLength - headerBytes) / 2 / perRecord);
  records = records > 0 ? Math.min(records, available) : available;
  const gain = (+pmax[k] - +pmin[k]) / (+dmax[k] - +dmin[k]), view = new DataView(buffer, headerBytes);
  const out = new Float32Array(records * nsamp[k]);
  for (let r = 0, o = 0; r < records; r++)
    for (let i = 0; i < nsamp[k]; i++) out[o++] = (view.getInt16((r * perRecord + offset + i) * 2, true) - +dmin[k]) * gain + +pmin[k];
  return { label: labels[k], fs, data: out };
}
