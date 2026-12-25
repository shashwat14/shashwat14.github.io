import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Article } from "@/components/Article";
import { ThemeToggle } from "@/components/ThemeToggle";
import { formatPostDate, getAllPosts, getPostBySlug } from "@/lib/posts";
import { SITE_URL } from "@/lib/site";

export const dynamicParams = false;

export function generateStaticParams() {
  return getAllPosts().map((post) => ({ slug: post.slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const post = getPostBySlug(slug);
  if (!post) return {};
  return {
    title: post.title,
    description: post.summary,
    openGraph: {
      type: "article",
      title: post.title,
      description: post.summary,
      url: `${SITE_URL}/posts/${post.slug}/`,
      publishedTime: post.date || undefined,
    },
  };
}

export default async function PostPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const post = getPostBySlug(slug);
  if (!post) notFound();

  return (
    <div className="min-h-dvh">
      <header className="safe-top fixed inset-x-0 top-0 z-20 bg-bg/85 backdrop-blur">
        <div className="flex h-12 items-center gap-1 px-2 text-sm sm:h-14 sm:px-4">
          <Link
            href="/"
            className="flex h-9 items-center gap-1 rounded-full pr-3 pl-2 text-muted hover:bg-hover hover:text-fg"
          >
            <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M11 4L6 9l5 5" />
            </svg>
            Posts
          </Link>
          <span className="flex-1" />
          <ThemeToggle className="rounded-full px-3 py-1.5 text-xs text-faint hover:bg-hover hover:text-muted" />
        </div>
      </header>

      <main className="mx-auto max-w-[40rem] px-5 pt-24 pb-24 sm:px-8 sm:pt-32">
        <article>
          <h1 className="font-serif text-[2rem] leading-tight font-semibold tracking-tight sm:text-[2.4rem]">
            {post.title}
          </h1>
          <p className="mt-3 flex items-center gap-3 text-sm text-faint">
            {post.date && <time dateTime={post.date}>{formatPostDate(post.date, "long")}</time>}
            {post.date && <span aria-hidden="true">·</span>}
            <span>{post.readingTimeMinutes} min read</span>
          </p>
          <div className="mt-10">
            <Article markdown={post.body} />
          </div>
        </article>
      </main>
    </div>
  );
}
