// Runs the trained network. The sums match forward() in train.py.

export function unpack(model) {
  return {
    ...model,
    layers: model.layers.map((l) => {
      const bytes = Uint8Array.from(atob(l.weights), (c) => c.charCodeAt(0));
      const whole = new Int8Array(bytes.buffer);
      return { ...l, weights: Float32Array.from(whole, (w) => w * l.scale) };
    }),
  };
}

// 784 brightness values in (0 to 1), ten probabilities out.
export function predict(model, pixels) {
  let x = pixels;
  model.layers.forEach((l, n) => {
    const out = Float32Array.from(l.biases);
    for (let i = 0; i < l.in; i++) {
      if (!x[i]) continue;
      for (let j = 0; j < l.out; j++) out[j] += x[i] * l.weights[i * l.out + j];
    }
    if (n < model.layers.length - 1) for (let j = 0; j < l.out; j++) out[j] = Math.max(out[j], 0);
    x = out;
  });
  const top = Math.max(...x);
  const e = Array.from(x, (v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b);
  return e.map((v) => v / sum);
}

// Turns a drawing (width x height values, 0 to 1) into the format the network
// learned from: 28 x 28, the digit fitted into 20 x 20, its weight in the middle.
export function shrink(ink, width, height) {
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (ink[y * width + x] > 0.1) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, scale = Math.max(w, h) / 20;

  // Finds the average ink under one small square, for any offset of the grid.
  const sample = (left, top) => {
    const out = new Float32Array(784), n = Math.max(2, Math.ceil(scale));
    for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) {
      let sum = 0;
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
        const x = Math.floor(left + (c + (b + 0.5) / n) * scale), y = Math.floor(top + (r + (a + 0.5) / n) * scale);
        if (x >= 0 && y >= 0 && x < width && y < height) sum += ink[y * width + x];
      }
      out[r * 28 + c] = sum / (n * n);
    }
    return out;
  };

  let mass = 0, mx = 0, my = 0;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const v = ink[y * width + x];
    mass += v; mx += v * (x + 0.5); my += v * (y + 0.5);
  }
  return sample(mx / mass - 14 * scale, my / mass - 14 * scale);
}
