"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import * as ort from "onnxruntime-web";
ort.env.wasm.numThreads = Math.max(2, Math.min(8, navigator.hardwareConcurrency || 4));
ort.env.wasm.simd = true;

type ModelKey = "u2netp" | "silueta";

const MODEL_PATHS: Record<ModelKey, string> = {
  u2netp: "/models/u2netp.onnx",
  silueta: "/models/silueta.onnx",
};

type EP = "webgpu" | "wasm";

async function createSessionWithFallback(modelUrl: string): Promise<{ session: ort.InferenceSession; ep: EP }> {
  // Try WebGPU first (if available)
  if ((navigator as any).gpu) {
    try {
      const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ["webgpu"] as any,
        graphOptimizationLevel: "all",
      });
      return { session, ep: "webgpu" };
    } catch (e: any) {
      // Known MaxPool ceil_mode issue → fall back
      if (!/ceil\(\).*MaxPool/i.test(e?.message || "")) {
        // If it's some other error, you can still fall back to WASM or rethrow.
        // Here we choose to fall back anyway.
      }
    }
  }

  // Fallback: WASM
  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"] as any,
    graphOptimizationLevel: "all",
  });
  return { session, ep: "wasm" };
}

export default function Page() {
  const [model, setModel] = useState<ModelKey>("u2netp");
  const [session, setSession] = useState<ort.InferenceSession | null>(null);
  const [status, setStatus] = useState<string>("Pick an image to start");
  const [busy, setBusy] = useState(false);

  const [fileUrl, setFileUrl] = useState<string>(""); // original preview
  const resultCanvasRef = useRef<HTMLCanvasElement>(null);
  const inputCanvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

useEffect(() => {
  let alive = true;
  (async () => {
    try {
      setStatus("Initializing model…");
      setBusy(true);
      const { session: s, ep } = await createSessionWithFallback(MODEL_PATHS[model]);
      if (!alive) return;
      setSession(s);
      setStatus(`Model ready (${ep})`);
    } catch (err: any) {
      setStatus("Init error: " + (err?.message || String(err)));
      setSession(null);
    } finally {
      setBusy(false);
    }
  })();
  return () => { alive = false; };
}, [model]);

  // Handle file selection, draw into input canvas
  const onPick = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setFileUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(file);
    });

    const bmp = await createImageBitmap(file);
    const inCanvas = inputCanvasRef.current!;
    inCanvas.width = bmp.width;
    inCanvas.height = bmp.height;
    const ictx = inCanvas.getContext("2d")!;
    ictx.clearRect(0, 0, inCanvas.width, inCanvas.height);
    ictx.drawImage(bmp, 0, 0);

    // Clear previous result
    const outCanvas = resultCanvasRef.current!;
    outCanvas.width = bmp.width;
    outCanvas.height = bmp.height;
    outCanvas.getContext("2d")!.clearRect(0, 0, outCanvas.width, outCanvas.height);

    setStatus("Image loaded");
  };

  const onRemoveBg = async () => {
    if (!session) {
      setStatus("Model not ready yet");
      return;
    }
    const inCanvas = inputCanvasRef.current!;
    if (!inCanvas.width || !inCanvas.height) {
      setStatus("Please upload an image first");
      return;
    }

    try {
      setBusy(true);
      setStatus("Preparing input…");

      // Determine input size from model metadata; default to 320 if dynamic/unknown.
      const inputName = session.inputNames[0];
      const meta = session.inputMetadata[inputName];
      const dims = meta?.dimensions ?? [1, 3, 320, 320];
      let targetH = Number(dims[dims.length - 2]);
      let targetW = Number(dims[dims.length - 1]);
      if (!Number.isFinite(targetH) || targetH <= 0) targetH = 320;
      if (!Number.isFinite(targetW) || targetW <= 0) targetW = 320;

      // Preprocess (letterbox to target size, CHW float32 normalized 0..1)
      const { chw, scaleInfo } = await preprocessToCHW(inCanvas, targetW, targetH);

      setStatus("Running inference…");
      const tensor = new ort.Tensor("float32", chw, [1, 3, targetH, targetW]);
      const out = await session.run({ [inputName]: tensor });

      // Use first output; typical shapes: [1,1,H,W] or [1,H,W]
      const outputName = session.outputNames[0];
      const t = out[outputName] as ort.Tensor;
      const mDims = t.dims;
      const mData = t.data as Float32Array;
      const MH = mDims[mDims.length - 2];
      const MW = mDims[mDims.length - 1];

      setStatus("Compositing…");
      // Paint result (white background + cutout with alpha from mask)
      composeResult(inputCanvasRef.current!, resultCanvasRef.current!, mData, MW, MH, scaleInfo);

      setStatus("Done (local)");
    } catch (err: any) {
      setStatus("Error: " + (err?.message || String(err)));
    } finally {
      setBusy(false);
    }
  };

  const onDownload = () => {
    const c = resultCanvasRef.current;
    if (!c || !c.width) return;
    const a = document.createElement("a");
    a.href = c.toDataURL("image/png");
    a.download = "cutout.png";
    a.click();
  };

  return (
    <div className="min-h-screen bg-neutral-50 text-neutral-900">
      {/* Topbar */}
      <header className="w-full border-b bg-white">
        <div className="mx-auto max-w-5xl px-4 py-3 flex items-center justify-between">
          <div className="text-lg font-semibold tracking-tight">
            BG Remover <span className="opacity-60">by</span> <span className="text-indigo-600">playKashyap</span>
          </div>
          <div className="text-sm opacity-70">{status}</div>
        </div>
      </header>

      {/* Container */}
      <main className="mx-auto max-w-5xl px-4 py-6">
        {/* Controls */}
        <div className="rounded-2xl border bg-white p-4 shadow-sm">
          <div className="flex flex-wrap items-center gap-3">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={onPick}
              className="block text-sm"
            />

            <div className="flex items-center gap-2">
              <label className="text-sm">Model:</label>
              <select
                value={model}
                onChange={(e) => setModel(e.target.value as ModelKey)}
                className="rounded-md border px-2 py-1 text-sm"
              >
                <option value="u2netp">U²-Netp (fastest, ~4.6MB)</option>
                <option value="silueta">Silueta (better edges, ~43MB)</option>
              </select>
            </div>

            <button
              onClick={onRemoveBg}
              disabled={busy || !session}
              className="rounded-md bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50"
            >
              {busy ? "Processing…" : "Remove BG"}
            </button>

            <button
              onClick={onDownload}
              className="rounded-md border px-3 py-1.5 text-sm font-medium"
            >
              Download PNG
            </button>
          </div>
        </div>

        {/* Preview columns */}
        <div className="mt-6 grid gap-4 md:grid-cols-2">
          <div className="rounded-2xl border bg-white p-3 shadow-sm">
            <div className="mb-2 text-sm font-medium opacity-70">Original</div>
            <div className="relative overflow-hidden rounded-lg border">
              <canvas ref={inputCanvasRef} className="max-h-[70vh] w-full" />
            </div>
          </div>

          <div className="rounded-2xl border bg-white p-3 shadow-sm">
            <div className="mb-2 text-sm font-medium opacity-70">Background removed</div>
            <div className="relative overflow-hidden rounded-lg border">
              <canvas ref={resultCanvasRef} className="max-h-[70vh] w-full" />
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

/**
 * Resize with letterboxing to targetW×targetH and return CHW float32 0..1.
 * Also returns scaleInfo to map mask back to original canvas size.
 */
async function preprocessToCHW(
  srcCanvas: HTMLCanvasElement,
  targetW: number,
  targetH: number
): Promise<{ chw: Float32Array; scaleInfo: { x: number; y: number; w: number; h: number; targetW: number; targetH: number } }> {
  const off = new OffscreenCanvas(targetW, targetH);
  const ctx = off.getContext("2d")!;
  const sx = targetW / srcCanvas.width;
  const sy = targetH / srcCanvas.height;
  const s = Math.min(sx, sy);
  const w = Math.round(srcCanvas.width * s);
  const h = Math.round(srcCanvas.height * s);
  const x = Math.floor((targetW - w) / 2);
  const y = Math.floor((targetH - h) / 2);

  ctx.clearRect(0, 0, targetW, targetH);
  ctx.drawImage(srcCanvas, 0, 0, srcCanvas.width, srcCanvas.height, x, y, w, h);
  const { data } = ctx.getImageData(0, 0, targetW, targetH);

  const chw = new Float32Array(1 * 3 * targetW * targetH);
  const area = targetW * targetH;
  for (let i = 0; i < area; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    chw[0 * area + i] = r;
    chw[1 * area + i] = g;
    chw[2 * area + i] = b;
  }

  return { chw, scaleInfo: { x, y, w, h, targetW, targetH } };
}

/**
 * Compose white background + alpha cutout from mask back to original canvas size.
 * Simple nearest-neighbor upscale; you can replace with better filtering later.
 */
function composeResult(
  srcCanvas: HTMLCanvasElement,
  dstCanvas: HTMLCanvasElement,
  mask: Float32Array,
  MW: number,
  MH: number,
  scaleInfo: { x: number; y: number; w: number; h: number; targetW: number; targetH: number }
) {
  const { x, y, w, h, targetW, targetH } = scaleInfo;

  // 1) Rebuild a targetW×targetH alpha image from mask
  const alphaOff = new OffscreenCanvas(targetW, targetH);
  const actx = alphaOff.getContext("2d", { willReadFrequently: true })!;
  const alphaImg = actx.createImageData(targetW, targetH);

  // Mask may be [H*W] or [1*H*W]; fill alpha channel
  // Nearest-neighbor copy into alphaImg with letterbox area transparent
  for (let yy = 0; yy < targetH; yy++) {
    for (let xx = 0; xx < targetW; xx++) {
      const i = (yy * targetW + xx) * 4;
      let a = 0;

      if (xx >= x && xx < x + w && yy >= y && yy < y + h) {
        // position inside the resized area → map to model mask
        const mx = Math.min(MW - 1, Math.floor(((xx - x) / w) * MW));
        const my = Math.min(MH - 1, Math.floor(((yy - y) / h) * MH));
        a = Math.max(0, Math.min(255, Math.round(mask[my * MW + mx] * 255)));
      } else {
        a = 0; // letterboxed borders: transparent
      }

      // white RGB for alpha frame is irrelevant; only alpha channel matters
      alphaImg.data[i + 0] = 255;
      alphaImg.data[i + 1] = 255;
      alphaImg.data[i + 2] = 255;
      alphaImg.data[i + 3] = a;
    }
  }
  actx.putImageData(alphaImg, 0, 0);

  // 2) Draw white bg, then the original, then clip with alpha (destination-in)
  const dctx = dstCanvas.getContext("2d")!;
  dctx.save();
  dctx.globalCompositeOperation = "source-over";
  dctx.fillStyle = "#ffffff";
  dctx.fillRect(0, 0, dstCanvas.width, dstCanvas.height);

  dctx.drawImage(srcCanvas, 0, 0);

  dctx.globalCompositeOperation = "destination-in";
  // scale alpha to original canvas size
  dctx.drawImage(alphaOff, 0, 0, targetW, targetH, 0, 0, dstCanvas.width, dstCanvas.height);
  dctx.restore();
}
