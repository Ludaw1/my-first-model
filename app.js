import { unpack, predict, shrink } from "./model.js?v=1";

const $ = (id) => document.getElementById(id);
const pad = $("pad"), ctx = pad.getContext("2d", { willReadFrequently: true });
const SIZE = pad.width;
let model = null, strokes = [], active = null, queued = false;

const bars = Array.from({ length: 10 }, (_, d) => {
  const li = document.createElement("li");
  li.innerHTML = `<span class="track"><span class="fill"></span></span><span>${d}</span>`;
  $("bars").append(li);
  return li;
});

function paint() {
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.strokeStyle = getComputedStyle(pad).getPropertyValue("--ink");
  ctx.lineWidth = 40;
  ctx.lineCap = ctx.lineJoin = "round";
  for (const s of strokes) {
    ctx.beginPath();
    ctx.moveTo(...s[0]);
    if (s.length === 1) ctx.lineTo(s[0][0] + 0.1, s[0][1]);
    for (let i = 1; i < s.length; i++) {
      const [x, y] = s[i], [px, py] = s[i - 1];
      ctx.quadraticCurveTo(px, py, (px + x) / 2, (py + y) / 2);
    }
    if (s.length > 1) ctx.lineTo(...s.at(-1));
    ctx.stroke();
  }
}

function read() {
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const ink = new Float32Array(SIZE * SIZE);
  for (let i = 0; i < ink.length; i++) ink[i] = rgba[i * 4 + 3] / 255; // only how solid the ink is, not its colour
  return shrink(ink, SIZE, SIZE);
}

function guess() {
  queued = false;
  paint();
  const pixels = strokes.length ? read() : null;
  showSmall(pixels);
  if (!model) return;
  const probs = pixels ? predict(model, pixels) : null;
  const best = probs ? probs.indexOf(Math.max(...probs)) : -1;
  bars.forEach((li, d) => {
    li.className = d === best ? "top" : "";
    li.querySelector(".fill").style.transform = `scaleY(${probs ? probs[d] : 0})`;
  });
  // The words wait until the finger lifts, so screen readers and eyes get one answer.
  if (active != null && probs) return;
  $("digit").textContent = probs ? best : "";
  if (!probs) { $("words").textContent = "Draw one digit, nice and big."; return; }
  const sure = Math.min(99.9, probs[best] * 100);
  const next = probs.map((p, d) => [p, d]).sort((a, b) => b[0] - a[0])[1][1];
  $("words").textContent = sure >= 90 ? `${sure >= 99 ? sure.toFixed(1) : Math.round(sure)}% sure.`
    : sure >= 60 ? `Probably, ${Math.round(sure)}% sure. It could be ${next}.`
    : `Not sure. It could also be ${next}.`;
}
const later = () => { if (!queued) { queued = true; requestAnimationFrame(guess); } };

function showSmall(pixels) {
  const c = $("small").getContext("2d"), img = c.createImageData(28, 28);
  for (let i = 0; i < 784; i++) img.data.set([255, 255, 255, pixels ? pixels[i] * 255 : 0], i * 4);
  c.putImageData(img, 0, 0);
}

const at = (e) => [(e.offsetX / pad.clientWidth) * SIZE, (e.offsetY / pad.clientHeight) * SIZE];
pad.addEventListener("pointerdown", (e) => {
  if (active != null) return;
  active = e.pointerId;
  pad.setPointerCapture(active);
  strokes.push([at(e)]);
  later();
});
pad.addEventListener("pointermove", (e) => {
  if (e.pointerId !== active) return;
  strokes.at(-1).push(at(e));
  later();
});
for (const end of ["pointerup", "pointercancel"]) pad.addEventListener(end, (e) => {
  if (e.pointerId !== active) return;
  active = null;
  later();
});
$("clear").onclick = () => { strokes = []; later(); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", later);

function about(m) {
  const wrong = [];
  m.confusion.forEach((row, real) => row.forEach((n, said) => { if (n && real !== said) wrong.push({ real, said, n }); }));
  wrong.sort((a, b) => b.n - a.n);
  const misses = wrong.reduce((sum, w) => sum + w.n, 0);
  $("score").textContent = `It practised on ${m.trainedOn.toLocaleString("en")} handwritten digits, then took a test on ${m.testedOn.toLocaleString("en")} it had never seen. ` +
    `It got ${(m.accuracy * 100).toFixed(1)}% right and ${misses} wrong. What it learned is stored in ${m.parameters.toLocaleString("en")} numbers.`;
  $("mixups").textContent = `Its most common mistakes: ${wrong.slice(0, 3).map((w) => `reading ${w.real} as ${w.said} (${w.n} times)`).join(", ")}.`;
  $("about").hidden = false;
}

try {
  const res = await fetch("./model.json?v=1");
  if (!res.ok) throw new Error(res.status);
  model = unpack(await res.json());
  about(model);
  guess();
} catch {
  $("words").textContent = "The model did not load. Check your connection and refresh the page.";
}
