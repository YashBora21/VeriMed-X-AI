// Chroma-key + despill + connected-component + tight-alpha-crop pipeline
// for cutting out studio product photography shot against a flat green backdrop.

export interface KeyedSubject {
  dataUrl: string;
  width: number;
  height: number;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Keys a chroma-green studio photo using normalized greenness:
 * alpha = 1 - smoothstep(0.10, 0.30, (G - max(R, B)) / G),
 * despills G down to max(R, B), keeps only the largest connected blob,
 * and crops tightly to the non-transparent alpha bounding box.
 */
export async function keyChromaSubject(src: string): Promise<KeyedSubject> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`Failed to load ${src}`));
    el.src = src;
  });

  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable");

  ctx.drawImage(img, 0, 0);
  const frame = ctx.getImageData(0, 0, w, h);
  const data = frame.data;
  const total = w * h;

  // 1. Chroma key + despill
  for (let i = 0; i < total; i++) {
    const idx = i * 4;
    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const maxRB = r > b ? r : b;

    const gNorm = g > 0 ? (g - maxRB) / g : 0;
    const alpha = 1 - smoothstep(0.10, 0.30, gNorm);
    data[idx + 3] = Math.round(alpha * 255);

    if (g > maxRB) {
      data[idx + 1] = maxRB;
    }
  }

  // 2. Keep only the largest connected foreground blob
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let bestPixels: number[] = [];

  for (let i = 0; i < total; i++) {
    if (visited[i] || data[i * 4 + 3] <= 16) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    const comp: number[] = [];

    while (head < tail) {
      const p = queue[head++];
      comp.push(p);
      const x = p % w;
      const y = (p - x) / w;

      if (x > 0) {
        const n = p - 1;
        if (!visited[n] && data[n * 4 + 3] > 16) { visited[n] = 1; queue[tail++] = n; }
      }
      if (x + 1 < w) {
        const n = p + 1;
        if (!visited[n] && data[n * 4 + 3] > 16) { visited[n] = 1; queue[tail++] = n; }
      }
      if (y > 0) {
        const n = p - w;
        if (!visited[n] && data[n * 4 + 3] > 16) { visited[n] = 1; queue[tail++] = n; }
      }
      if (y + 1 < h) {
        const n = p + w;
        if (!visited[n] && data[n * 4 + 3] > 16) { visited[n] = 1; queue[tail++] = n; }
      }
    }

    if (comp.length > bestPixels.length) {
      bestPixels = comp;
    }
  }

  const keep = new Uint8Array(total);
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let k = 0; k < bestPixels.length; k++) {
    const p = bestPixels[k];
    keep[p] = 1;
    if (data[p * 4 + 3] > 12) {
      const x = p % w;
      const y = (p - x) / w;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  for (let i = 0; i < total; i++) {
    if (!keep[i]) data[i * 4 + 3] = 0;
  }

  ctx.putImageData(frame, 0, 0);

  if (maxX < minX || maxY < minY) {
    return { dataUrl: canvas.toDataURL("image/png"), width: w, height: h };
  }

  // 3. Trim tightly to alpha bounding box
  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  const out = document.createElement("canvas");
  out.width = cropW;
  out.height = cropH;
  const outCtx = out.getContext("2d");
  if (!outCtx) throw new Error("2D output context unavailable");
  outCtx.drawImage(canvas, minX, minY, cropW, cropH, 0, 0, cropW, cropH);

  return {
    dataUrl: out.toDataURL("image/png"),
    width: cropW,
    height: cropH,
  };
}
