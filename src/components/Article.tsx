import ReactMarkdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { createHeadingSlugger } from "@/lib/headingSlug";
import { VizFigure } from "./viz/VizFigure";

interface AstNode {
  type: string;
  tagName?: string;
  value?: string;
  children?: AstNode[];
  properties?: Record<string, unknown>;
  data?: Record<string, unknown>;
}

const SAFE_ANCHOR_FULL_RE = /^<a\s+id="([A-Za-z][A-Za-z0-9_-]*)"\s*>\s*<\/a>$/;
const SAFE_ANCHOR_OPEN_RE = /^<a\s+id="([A-Za-z][A-Za-z0-9_-]*)"\s*>$/;
const SAFE_ANCHOR_CLOSE_RE = /^<\/a>$/;

function makeAnchorNode(id: string): AstNode {
  return {
    type: "anchorTarget",
    data: {
      hName: "span",
      hProperties: { id, className: ["anchor-target"] },
    },
  };
}

function remarkSafeAnchors() {
  return (tree: AstNode) => {
    const walk = (node: AstNode) => {
      if (!node.children) return;
      const next: AstNode[] = [];
      for (let i = 0; i < node.children.length; i++) {
        const child = node.children[i];
        if (child.type === "html" && typeof child.value === "string") {
          const full = child.value.trim().match(SAFE_ANCHOR_FULL_RE);
          if (full) {
            next.push(makeAnchorNode(full[1]));
            continue;
          }
          const open = child.value.trim().match(SAFE_ANCHOR_OPEN_RE);
          const sibling = node.children[i + 1];
          if (
            open &&
            sibling?.type === "html" &&
            typeof sibling.value === "string" &&
            SAFE_ANCHOR_CLOSE_RE.test(sibling.value.trim())
          ) {
            next.push(makeAnchorNode(open[1]));
            i += 1;
            const after = node.children[i + 1];
            if (after?.type === "text" && typeof after.value === "string" && after.value.startsWith("\n")) {
              after.value = after.value.slice(1);
            }
            continue;
          }
        }
        walk(child);
        next.push(child);
      }
      node.children = next;
    };
    walk(tree);
  };
}

function textContent(node: AstNode): string {
  if (typeof node.value === "string") return node.value;
  if (!node.children) return "";
  return node.children.map(textContent).join("");
}

function rehypeHeadingIds() {
  return (tree: AstNode) => {
    const slug = createHeadingSlugger();
    const walk = (node: AstNode) => {
      if (node.type === "element" && (node.tagName === "h1" || node.tagName === "h2" || node.tagName === "h3")) {
        const text = textContent(node).trim();
        if (text) {
          node.properties = { ...node.properties, id: slug(text) };
        }
      }
      node.children?.forEach(walk);
    };
    walk(tree);
  };
}

function rehypeKatexSharedMacros() {
  return (...args: Parameters<ReturnType<typeof rehypeKatex>>) =>
    rehypeKatex({ trust: false, macros: {}, globalGroup: true })(...args);
}

const components: Components = {
  pre({ node, children, ...rest }) {
    const code = node?.children[0];
    const classes = code?.type === "element" ? code.properties.className : undefined;
    if (Array.isArray(classes) && classes.includes("language-vega-lite") && code?.type === "element") {
      const text = code.children.map((c) => (c.type === "text" ? c.value : "")).join("");
      return <VizFigure source={text} />;
    }
    return <pre {...rest}>{children}</pre>;
  },
};

export function Article({ markdown }: { markdown: string }) {
  return (
    <div className="article">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath, remarkSafeAnchors]}
        rehypePlugins={[rehypeHeadingIds, rehypeKatexSharedMacros]}
        components={components}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  );
}
