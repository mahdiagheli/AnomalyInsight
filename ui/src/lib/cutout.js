const cache = new Map();
const inflight = new Map();

function sample(data, width, x, y) {
  const i = (y * width + x) * 4;
  return [data[i], data[i + 1], data[i + 2]];
}

export function cutoutImage(src) {
  if (cache.has(src)) return Promise.resolve(cache.get(src));
  if (inflight.has(src)) return inflight.get(src);

  const task = new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, 1100 / img.naturalHeight);
      const width = Math.max(1, Math.round(img.naturalWidth * scale));
      const height = Math.max(1, Math.round(img.naturalHeight * scale));
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, width, height);
      const image = ctx.getImageData(0, 0, width, height);
      const data = image.data;

      const corners = [
        sample(data, width, 1, 1),
        sample(data, width, width - 2, 1),
        sample(data, width, 1, height - 2),
        sample(data, width, width - 2, height - 2),
      ];
      const key = corners
        .reduce((acc, c) => [acc[0] + c[0], acc[1] + c[1], acc[2] + c[2]], [0, 0, 0])
        .map((v) => v / corners.length);

      const hard = 72;
      const soft = 48;
      const seen = new Uint8Array(width * height);
      const qx = new Int32Array(width * height);
      const qy = new Int32Array(width * height);
      let head = 0;
      let tail = 0;

      const consider = (x, y) => {
        if (x < 0 || y < 0 || x >= width || y >= height) return;
        const p = y * width + x;
        if (seen[p]) return;
        const i = p * 4;
        const dist = Math.hypot(data[i] - key[0], data[i + 1] - key[1], data[i + 2] - key[2]);
        if (dist > hard + soft) return;
        seen[p] = 1;
        qx[tail] = x;
        qy[tail] = y;
        tail += 1;
      };

      for (let x = 0; x < width; x += 1) {
        consider(x, 0);
        consider(x, height - 1);
      }
      for (let y = 0; y < height; y += 1) {
        consider(0, y);
        consider(width - 1, y);
      }

      const greenKey = key[1] > key[0] + 25 && key[1] > key[2] + 25;

      while (head < tail) {
        const x = qx[head];
        const y = qy[head];
        head += 1;
        const i = (y * width + x) * 4;
        const dist = Math.hypot(data[i] - key[0], data[i + 1] - key[1], data[i + 2] - key[2]);
        if (dist <= hard) data[i + 3] = 0;
        else data[i + 3] = Math.round(((dist - hard) / soft) * 255);

        if (greenKey && data[i + 3] < 250) {
          const cap = Math.max(data[i], data[i + 2]);
          if (data[i + 1] > cap) data[i + 1] = cap;
        }

        consider(x - 1, y);
        consider(x + 1, y);
        consider(x, y - 1);
        consider(x, y + 1);
      }

      for (let i = 0; i < data.length; i += 4) {
        const maxChannel = Math.max(data[i], data[i + 2]);
        const excess = data[i + 1] - maxChannel;
        if (excess > 8) {
          data[i + 1] = maxChannel;
          data[i + 3] = Math.max(0, data[i + 3] - excess * 5);
        }
      }

      ctx.putImageData(image, 0, 0);

      let minX = width;
      let minY = height;
      let maxX = -1;
      let maxY = -1;
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          if (data[(y * width + x) * 4 + 3] > 18) {
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
          }
        }
      }

      let url = src;
      if (maxX >= 0) {
        const pad = 6;
        minX = Math.max(0, minX - pad);
        minY = Math.max(0, minY - pad);
        maxX = Math.min(width - 1, maxX + pad);
        maxY = Math.min(height - 1, maxY + pad);
        const cropW = maxX - minX + 1;
        const cropH = maxY - minY + 1;
        const out = document.createElement("canvas");
        out.width = cropW;
        out.height = cropH;
        out.getContext("2d").drawImage(canvas, minX, minY, cropW, cropH, 0, 0, cropW, cropH);
        url = out.toDataURL("image/png");
      }

      cache.set(src, url);
      inflight.delete(src);
      resolve(url);
    };
    img.onerror = () => {
      cache.set(src, src);
      inflight.delete(src);
      resolve(src);
    };
    img.src = src;
  });

  inflight.set(src, task);
  return task;
}
