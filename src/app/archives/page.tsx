import type { Metadata } from "next";
import Link from "next/link";
import { SiteShell } from "@/components/SiteChrome";
import { formatPostDate, getAllPosts } from "@/lib/posts";

export const metadata: Metadata = {
  title: "Archive",
  description: "All posts, chronologically.",
};

export default function ArchivesPage() {
  const posts = getAllPosts();
  const byYear = new Map<string, typeof posts>();
  for (const post of posts) {
    const year = post.date ? post.date.slice(0, 4) : "Undated";
    const group = byYear.get(year) ?? [];
    group.push(post);
    byYear.set(year, group);
  }

  return (
    <SiteShell active="archives">
      <h1 className="font-serif text-2xl font-semibold tracking-tight">Archive</h1>

      {posts.length === 0 ? (
        <p className="mt-8 font-serif text-muted">Nothing published yet.</p>
      ) : (
        <div className="mt-10 space-y-10">
          {Array.from(byYear.entries()).map(([year, items]) => (
            <section key={year}>
              <h2 className="mb-2 text-xs font-medium tracking-wide text-faint uppercase">{year}</h2>
              <ul className="divide-y divide-line">
                {items.map((post) => (
                  <li key={post.slug} className="-mx-3 rounded-lg px-3 py-3.5 transition-colors hover:bg-hover">
                    <Link
                      href={`/posts/${post.slug}/`}
                      className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-4"
                    >
                      <span className="font-serif text-lg text-fg">{post.title}</span>
                      {post.date && (
                        <time dateTime={post.date} className="shrink-0 text-xs text-faint">
                          {formatPostDate(post.date, "short")}
                        </time>
                      )}
                    </Link>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      )}
    </SiteShell>
  );
}
