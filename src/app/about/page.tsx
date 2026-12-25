import type { Metadata } from "next";
import { Article } from "@/components/Article";
import { SiteShell } from "@/components/SiteChrome";
import { getAboutPage } from "@/lib/posts";

export function generateMetadata(): Metadata {
  const page = getAboutPage();
  return {
    title: page.title,
    description: page.summary || undefined,
  };
}

export default function AboutPage() {
  const page = getAboutPage();

  return (
    <SiteShell active="about">
      <article className="max-w-[40rem]">
        <h1 className="font-serif text-[2rem] leading-tight font-semibold tracking-tight sm:text-[2.2rem]">
          {page.title}
        </h1>
        <div className="mt-8">
          <Article markdown={page.body} />
        </div>
      </article>
    </SiteShell>
  );
}
