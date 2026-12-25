import Link from "next/link";
import { SITE_TITLE } from "@/lib/site";
import { ThemeToggle } from "./ThemeToggle";

const NAV_ITEMS = [
  { href: "/", label: "Posts" },
  { href: "/archives/", label: "Archive" },
  { href: "/about/", label: "About" },
] as const;

export function SiteShell({
  active,
  children,
}: {
  active: "posts" | "archives" | "about";
  children: React.ReactNode;
}) {
  return (
    <main className="safe-top mx-auto flex min-h-dvh max-w-[44rem] flex-col px-5 sm:px-8">
      <header className="flex items-center justify-between pt-10 pb-12 sm:pt-16">
        <Link href="/" className="font-serif text-xl tracking-tight text-fg">
          {SITE_TITLE}
        </Link>
        <nav aria-label="Primary" className="flex items-center gap-5 text-sm">
          {NAV_ITEMS.map((item) => {
            const isCurrent =
              (active === "posts" && item.href === "/") ||
              (active === "archives" && item.href === "/archives/") ||
              (active === "about" && item.href === "/about/");
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={isCurrent ? "page" : undefined}
                className={
                  isCurrent
                    ? "text-fg transition-colors"
                    : "text-muted transition-colors hover:text-fg"
                }
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
      </header>

      <div className="flex-1">{children}</div>

      <footer className="safe-bottom mt-auto flex justify-end py-8 text-xs text-faint">
        <ThemeToggle className="hover:text-muted" />
      </footer>
    </main>
  );
}
