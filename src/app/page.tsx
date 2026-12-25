import Link from "next/link";
import { SiteShell } from "@/components/SiteChrome";
import { formatPostDate, getAllPosts } from "@/lib/posts";

export default function HomePage() {
  const posts = getAllPosts();

  return (
    <SiteShell active="posts">
      {posts.length === 0 ? (
        <div className="py-24 text-center">
          <p className="font-serif text-lg text-muted">Nothing here yet.</p>
        </div>
      ) : (
        <ul className="divide-y divide-line">
          {posts.map((post) => (
            <li key={post.slug} className="-mx-3 rounded-lg px-3 py-4 transition-colors hover:bg-hover">
              <Link href={`/posts/${post.slug}/`} className="block">
                <span className="font-serif text-lg text-fg">{post.title}</span>
                {post.summary && <p className="mt-1 line-clamp-1 text-sm text-muted">{post.summary}</p>}
                <div className="mt-1.5 flex items-center gap-4 text-xs text-faint">
                  {post.date && <time dateTime={post.date}>{formatPostDate(post.date, "short")}</time>}
                  <span>{post.readingTimeMinutes} min read</span>
                </div>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </SiteShell>
  );
}
