"use client";

import { useEffect, useState } from "react";

export default function BackgroundRemover() {
  const [worker, setWorker] = useState<Worker | null>(null);

  useEffect(() => {
    // ✅ Create worker on mount
    const segWorker = new Worker(
      new URL("", import.meta.url),
      { type: "module" }
    );

    segWorker.onmessage = (event) => {
      console.log("Worker message:", event.data);
    };

    setWorker(segWorker);

    // cleanup
    return () => segWorker.terminate();
  }, []);

  return (
    <div>
      <h1>Background Remover</h1>
      <button
        onClick={() => {
          worker?.postMessage({ type: "ping" });
        }}
      >
        Test Worker
      </button>
    </div>
  );
}
