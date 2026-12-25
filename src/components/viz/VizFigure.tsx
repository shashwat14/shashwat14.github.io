"use client";

import { useEffect, useRef, useState } from "react";
import { onThemeChange, renderViz } from "./renderViz";

export function VizFigure({ source, className = "viz-figure" }: { source: string; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [themeTick, setThemeTick] = useState(0);

  useEffect(() => onThemeChange(() => setThemeTick((n) => n + 1)), []);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let finalize: (() => void) | undefined;
    let cancelled = false;
    setError(null);
    renderViz(el, source).then(
      (f) => (cancelled ? f() : (finalize = f)),
      (err: unknown) => !cancelled && setError(err instanceof Error ? err.message : String(err)),
    );
    return () => {
      cancelled = true;
      finalize?.();
      el.replaceChildren();
    };
  }, [source, themeTick]);

  return (
    <figure className={className}>
      <div ref={ref} />
      {error && <p className="viz-error">Figure can’t be drawn: {error}</p>}
    </figure>
  );
}
