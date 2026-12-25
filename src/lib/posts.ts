import fs from "node:fs";
import path from "node:path";
import { createHeadingSlugger } from "./headingSlug";

const CONTENT_DIR = path.join(process.cwd(), "content");
const POSTS_DIR = path.join(CONTENT_DIR, "posts");

export interface Heading {
  level: 1 | 2 | 3;
  text: string;
  id: string;
}

export interface PostSummary {
  slug: string;
  title: string;
  date: string;
  summary: string;
  readingTimeMinutes: number;
}

export interface Post extends PostSummary {
  body: string;
  headings: Heading[];
  showToc: boolean;
}

export interface StaticPage {
  title: string;
  summary: string;
  body: string;
}

function parseScalar(raw: string): string | boolean {
  const trimmed = raw.trim();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (trimmed.startsWith('"') && trimmed.endsWith('"') && trimmed.length >= 2) {
    try {
      const parsed = JSON.parse(trimmed);
      if (typeof parsed === "string") return parsed;
    } catch {
      return trimmed.slice(1, -1);
    }
  }
  if (trimmed.startsWith("'") && trimmed.endsWith("'") && trimmed.length >= 2) {
    return trimmed.slice(1, -1).replace(/''/g, "'");
  }
  return trimmed;
}

export function parseFrontmatter(source: string): { data: Record<string, string | boolean>; body: string } {
  const normalized = source.replace(/\r\n/g, "\n");
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) return { data: {}, body: normalized };

  const [, rawMeta, body] = match;
  const data: Record<string, string | boolean> = {};
  for (const line of rawMeta.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const colon = trimmed.indexOf(":");
    if (colon === -1) continue;
    const key = trimmed.slice(0, colon).trim();
    const value = trimmed.slice(colon + 1);
    if (key) data[key] = parseScalar(value);
  }
  return { data, body: body.replace(/^\n+/, "") };
}

function stripInlineMarkdown(text: string): string {
  return text
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/[*_~]+/g, "")
    .replace(/\$([^$]+)\$/g, "$1")
    .trim();
}

function extractExcerpt(markdown: string): string {
  const cleaned = markdown
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\$\$[\s\S]*?\$\$/g, " ")
    .replace(/^#{1,6}\s+.*$/gm, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/[#>*_`~]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (cleaned.length <= 180) return cleaned;
  return cleaned.slice(0, 177).replace(/\s+\S*$/, "") + "…";
}

function estimateReadingTimeMinutes(markdown: string): number {
  const prose = markdown
    .replace(/```vega-lite[\s\S]*?```/g, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/[#>*_`~[\]()]/g, " ");
  const words = prose.trim().split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words / 220));
}

function extractHeadings(markdown: string): Heading[] {
  const slug = createHeadingSlugger();
  const headings: Heading[] = [];
  let inFence = false;

  for (const line of markdown.split("\n")) {
    if (/^\s*```/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const match = line.match(/^(#{1,3})\s+(.+?)\s*#*$/);
    if (!match) continue;
    const level = match[1].length as 1 | 2 | 3;
    const text = stripInlineMarkdown(match[2]);
    if (!text) continue;
    headings.push({ level, text, id: slug(text) });
  }
  return headings;
}

function readPostFile(filename: string): (Post & { draft: boolean }) | null {
  const fullPath = path.join(POSTS_DIR, filename);
  const raw = fs.readFileSync(fullPath, "utf8");
  const { data, body } = parseFrontmatter(raw);
  const stem = filename.replace(/\.md$/i, "");
  const slug = typeof data.slug === "string" && data.slug.trim() ? data.slug.trim() : stem;
  const title = typeof data.title === "string" && data.title.trim() ? data.title.trim() : stem;
  const date = typeof data.date === "string" ? data.date.trim().slice(0, 10) : "";
  const summary =
    typeof data.summary === "string" && data.summary.trim() ? data.summary.trim() : extractExcerpt(body);
  const draft = data.draft === true;
  const showToc = data.ShowToc !== false && data.showToc !== false;

  return {
    slug,
    title,
    date,
    summary,
    body,
    readingTimeMinutes: estimateReadingTimeMinutes(body),
    headings: extractHeadings(body),
    showToc,
    draft,
  };
}

export function getAllPosts(): PostSummary[] {
  if (!fs.existsSync(POSTS_DIR)) return [];
  const files = fs.readdirSync(POSTS_DIR).filter((name) => name.endsWith(".md"));
  const posts: PostSummary[] = [];
  for (const file of files) {
    const post = readPostFile(file);
    if (!post || post.draft) continue;
    posts.push({
      slug: post.slug,
      title: post.title,
      date: post.date,
      summary: post.summary,
      readingTimeMinutes: post.readingTimeMinutes,
    });
  }
  return posts.sort((a, b) => b.date.localeCompare(a.date) || a.title.localeCompare(b.title));
}

export function getPostBySlug(slug: string): Post | null {
  if (!fs.existsSync(POSTS_DIR)) return null;
  const files = fs.readdirSync(POSTS_DIR).filter((name) => name.endsWith(".md"));
  for (const file of files) {
    const post = readPostFile(file);
    if (!post || post.draft) continue;
    if (post.slug === slug) {
      return {
        slug: post.slug,
        title: post.title,
        date: post.date,
        summary: post.summary,
        readingTimeMinutes: post.readingTimeMinutes,
        body: post.body,
        headings: post.headings,
        showToc: post.showToc,
      };
    }
  }
  return null;
}

export function getAboutPage(): StaticPage {
  const aboutPath = path.join(CONTENT_DIR, "about.md");
  const raw = fs.readFileSync(aboutPath, "utf8");
  const { data, body } = parseFrontmatter(raw);
  return {
    title: typeof data.title === "string" && data.title.trim() ? data.title.trim() : "About",
    summary: typeof data.summary === "string" ? data.summary.trim() : "",
    body,
  };
}

export function formatPostDate(isoDate: string, style: "long" | "short" = "long"): string {
  if (!isoDate) return "";
  const parsed = new Date(`${isoDate}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return isoDate;
  return new Intl.DateTimeFormat("en-US", {
    year: "numeric",
    month: style === "long" ? "long" : "short",
    day: "numeric",
    timeZone: "UTC",
  }).format(parsed);
}
