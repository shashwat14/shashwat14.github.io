const FORBIDDEN_KEYS = new Set(["url", "href"]);
const FORBIDDEN_OPTION_KEYS = new Set(["usermeta", "embedOptions"]);
const MAX_SEQUENCE_POINTS = 20_000;

export function parseVizSpec(source: string): Record<string, unknown> {
  let spec: unknown;
  try {
    spec = JSON.parse(source);
  } catch (err) {
    throw new Error(`Invalid JSON: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (!spec || typeof spec !== "object" || Array.isArray(spec)) {
    throw new Error("The figure must be a JSON object.");
  }
  const walk = (value: unknown) => {
    if (Array.isArray(value)) {
      value.forEach(walk);
      return;
    }
    if (!value || typeof value !== "object") return;
    for (const [key, child] of Object.entries(value)) {
      if (FORBIDDEN_KEYS.has(key)) {
        throw new Error(`“${key}” is not allowed: figures can’t load external data or links.`);
      }
      if (FORBIDDEN_OPTION_KEYS.has(key)) {
        throw new Error(`“${key}” is not allowed in figure definitions.`);
      }
      if ((key === "mark" || key === "type") && child === "image") {
        throw new Error("Image marks are not allowed.");
      }
      if (key === "sequence" && child && typeof child === "object" && !Array.isArray(child)) {
        const seq = child as { start?: unknown; stop?: unknown; step?: unknown };
        const start = typeof seq.start === "number" ? seq.start : Number.NaN;
        const stop = typeof seq.stop === "number" ? seq.stop : Number.NaN;
        const step = seq.step === undefined ? 1 : typeof seq.step === "number" ? seq.step : Number.NaN;
        if (!Number.isFinite(start) || !Number.isFinite(stop) || !Number.isFinite(step) || step === 0) {
          throw new Error("Sequence start, stop, and step must be finite numbers (with non-zero step).");
        }
        if (Math.abs((stop - start) / step) > MAX_SEQUENCE_POINTS) {
          throw new Error(`Sequence generates too many points (max ${MAX_SEQUENCE_POINTS.toLocaleString()}).`);
        }
      }
      walk(child);
    }
  };
  walk(spec);
  return spec as Record<string, unknown>;
}
