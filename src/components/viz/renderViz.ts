import type { Loader } from "vega";
import type { Config } from "vega-lite";
import { parseVizSpec } from "@/lib/viz";

const blockedLoad = () => Promise.reject(new Error("Figures can’t load external data or links."));
const BLOCKED_LOADER: Loader = {
  load: blockedLoad,
  sanitize: blockedLoad,
  http: blockedLoad,
  file: blockedLoad,
};

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function themeConfig(): Config {
  const fg = cssVar("--fg");
  const muted = cssVar("--muted");
  const line = cssVar("--line");
  const font = cssVar("--font-ui") || "system-ui, sans-serif";
  return {
    background: "transparent",
    font,
    view: { stroke: null },
    title: { color: fg, font, fontWeight: 600, fontSize: 14, anchor: "start", offset: 12 },
    axis: {
      labelColor: muted,
      titleColor: fg,
      titleFontWeight: 500,
      domainColor: line,
      tickColor: line,
      gridColor: line,
      labelFont: font,
      titleFont: font,
    },
    legend: { labelColor: muted, titleColor: fg, labelFont: font, titleFont: font, titleFontWeight: 500 },
    header: { labelColor: muted, titleColor: fg },
    text: { color: fg },
  };
}

function isSingleView(spec: Record<string, unknown>) {
  return ("mark" in spec || "layer" in spec) && !("facet" in spec) && !("repeat" in spec);
}

export function onThemeChange(cb: () => void): () => void {
  let dark = document.documentElement.classList.contains("dark");
  const observer = new MutationObserver(() => {
    const next = document.documentElement.classList.contains("dark");
    if (next === dark) return;
    dark = next;
    cb();
  });
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return () => observer.disconnect();
}

export async function renderViz(el: HTMLElement, source: string): Promise<() => void> {
  const spec = parseVizSpec(source);
  if (isSingleView(spec) && spec.width === undefined) spec.width = "container";
  const [{ default: embed }, { expressionInterpreter }] = await Promise.all([
    import("vega-embed"),
    import("vega-interpreter"),
  ]);
  const result = await embed(el, spec as never, {
    actions: false,
    renderer: "svg",
    ast: true,
    expr: expressionInterpreter,
    loader: BLOCKED_LOADER,
    config: themeConfig(),
  });
  if (typeof spec.description === "string") el.setAttribute("aria-label", spec.description);
  el.setAttribute("role", "img");
  return () => result.finalize();
}
