import Link from "next/link";
import { SiteShell } from "@/components/SiteChrome";

export default function NotFound() {
  return (
    <SiteShell active="posts">
      <div className="py-20">
        <h1 className="font-serif text-2xl font-semibold tracking-tight">Page not found</h1>
        <p className="mt-3 text-sm text-muted">The page you’re looking for doesn’t exist.</p>
        <Link href="/" className="mt-6 inline-block text-sm text-accent hover:underline">
          Back to posts
        </Link>
      </div>
    </SiteShell>
  );
}
