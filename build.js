import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { parse } from "smol-toml";
import { escape, render } from "./markdown.js";

const base = "https://anj1.github.io/research/";
const name = "A Nejati's blog";
const read = file => readFileSync(file, "utf8");
const longFormat = new Intl.DateTimeFormat("en-US", { dateStyle: "long", timeZone: "UTC" });
const listFormat = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeZone: "UTC" });

function write(file, text) {
  const output = join("public", file);
  mkdirSync(dirname(output), { recursive: true });
  writeFileSync(output, text.trim() + "\n");
}

// Keep the author's calendar date even when the UTC date is different.
function time(value, format = longFormat) {
  const iso = value.toISOString().replace(".000", "");
  const day = new Date(iso.slice(0, 10));
  return `<time datetime="${iso}">${format.format(day)}</time>`;
}

function collection(section) {
  const entries = [];
  for (const file of readdirSync("content/" + section, { withFileTypes: true })) {
    if (!file.isDirectory() && !file.name.endsWith(".md")) continue;
    const slug = basename(file.name, ".md");
    if (!/^[a-z0-9_-]+$/.test(slug)) throw new Error("Invalid URL slug: " + slug);
    const path = `${section}/${slug}/`;
    const src = join("content", section, file.name, file.isDirectory() ? "index.md" : "");
    const parts = read(src).match(/^\+\+\+\r?\n([\s\S]*?)\r?\n\+\+\+\r?\n([\s\S]*)$/);
    if (!parts) throw new Error("Missing front matter in " + src);
    const meta = parse(parts[1]);
    if (meta.draft) continue;
    if (!meta.title || (!meta.date && path !== "bubble/about/")) {
      throw new Error("Expected title and date in " + src);
    }
    if (file.isDirectory()) {
      cpSync(dirname(src), "public/" + path, {
        recursive: true,
        filter: source => !source.endsWith(".md"),
      });
    }
    entries.push({ ...meta, slug, path, body: render(parts[2], meta.math) });
  }
  return entries.sort((a, b) => (b.date ?? 0) - (a.date ?? 0));
}

function page(path, content, {title, description, math, body = ""} = {}) {
  const root = path.replace(/[^/]+\//g, "../") || "./";
  const current = ' aria-current="page"';
  const isBubble = path.startsWith("bubble/");
  const assets = isBubble ? '<link rel="stylesheet" href="../page.css">' : `
  <link rel="alternate" type="application/rss+xml" title="${name}" href="${root}${path ? "posts/" : ""}index.xml">
  <script src="${root}js/theme-switch.js"></script>
  ${body.includes("<pre>") ? `<script defer src="${root}js/copy-code.js"></script>` : ""}
  <link rel="stylesheet" href="${root}css/site.css">`;
  const header = isBubble ? "" : `
  <header class="masthead">
    <a class="brand" href="${root}">${name}</a>
    <nav class="menu" aria-label="Main">
      <a href="${root}"${path ? "" : current}>/home</a>
      <a href="${root}posts/"${path === "posts/" ? current : ""}>/posts</a>
      <a href="${root}bubble/">/bubble</a>
      <button hidden id="theme" type="button">/theme</button>
    </nav>
  </header>`;
  write(path + "index.html", `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${title ? escape(title) + " · " : ""}${isBubble ? "Bubble" : name}</title>
  <meta name="description" content="${escape(description || "Writing by Alireza Nejati")}">
  <link rel="canonical" href="${base}${path}">
  <link rel="icon" href="${root}favicon.ico">
  ${math ? `<link rel="stylesheet" href="${root}math/katex.min.css">` : ""}
  ${assets}
</head>
<body id="top"${isBubble ? ' class="page"' : ""}>
  ${header}
  <main>
${content}
  </main>
</body>
</html>`);
}

function share(post) {
  const url = base + post.path;
  const title = post.title;
  const links = [
    ["X / Twitter", "https://twitter.com/intent/tweet", {url, text: title}],
    ["Reddit", "https://www.reddit.com/submit", {url, title}],
    ["LinkedIn", "https://www.linkedin.com/sharing/share-offsite/", {url}],
    ["Facebook", "https://www.facebook.com/sharer/sharer.php", {u: url}],
    ["Hacker News", "https://news.ycombinator.com/submitlink", {u: url, t: title}],
    ["Email", "mailto:", {subject: title, body: title + "\n\n" + url}],
  ];
  return links.map(([label, prefix, params]) => {
    const query = new URLSearchParams(params).toString().replaceAll("+", "%20");
    return `<a href="${prefix}?${escape(query)}" rel="nofollow noopener noreferrer" target="_blank">${label}</a>`;
  }).join("\n");
}

function dates(post) {
  if (!post.date) return "";
  const edit = post.edited ? ` <span class="edited">(Edited: ${time(post.edited)})</span>` : "";
  return `<p class="date">${time(post.date)}${edit}</p>`;
}

function research(posts) {
  for (const path of ["", "posts/"]) {
    const intro = path ? '<nav class="breadcrumbs" aria-label="Breadcrumb"><a href="../">Home</a> / Posts</nav>' :
      `${render(read("content/index.md"))}
       <a class="github" href="https://github.com/anj1" rel="me" aria-label="GitHub">${read("static/github.svg")}</a>`;
    const items = posts.map(p => `<li>${time(p.date, listFormat)} <a href="${path ? "" : "posts/"}${p.slug}/">${escape(p.title)}</a></li>`);
    page(path, `${intro}
    <h1>Posts</h1>
    <ul class="posts">
      ${items.join("\n      ")}
    </ul>`, { title: path ? "Posts" : "" });
    feed(path, posts);
  }

  posts.forEach((post, index) => {
    const older = posts[index + 1], newer = posts[index - 1];
    page(post.path, `
    <nav class="breadcrumbs" aria-label="Breadcrumb"><a href="../../">Home</a> / <a href="../">Posts</a> / ${escape(post.title)}</nav>
    <article>
      <header>
        <h1>${escape(post.title)}</h1>
        ${post.author ? `<p>${escape(post.author)}</p>` : ""}
        ${dates(post)}
      </header>
      ${post.body}
    </article>
    <nav class="share" aria-label="Share this post">
      <span>Share this post</span>
      ${share(post)}
    </nav>
    <nav class="adjacent" aria-label="Adjacent posts">
      ${older ? `<a href="../${older.slug}/" rel="prev">← ${escape(older.title)}</a>` : ""}
      ${newer ? `<a href="../${newer.slug}/" rel="next">${escape(newer.title)} →</a>` : ""}
    </nav>
    <p class="top"><a href="#top">back to top</a></p>`, post);
  });
}

function feed(path, posts) {
  const items = posts.map(p => `    <item>
      <title>${escape(p.title)}</title>
      <link>${base}${p.path}</link>
      <guid>${base}${p.path}</guid>
      <pubDate>${p.date.toUTCString()}</pubDate>
      <description>${escape(p.description || "")}</description>
    </item>`);
  write(path + "index.xml", `<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0">
  <channel>
    <title>${name}</title>
    <link>${base}${path}</link>
    <description>Research by Alireza Nejati</description>
${items.join("\n")}
  </channel>
</rss>`);
}

function bubble(entries) {
  const links = entries.map(p => `<a href="${p.slug}/" data-size="${p.date ? 1.2 : 0.8}">${escape(p.title)}</a>`);
  write("bubble/index.html", read("templates/bubble.html").replace("<!-- articles -->", () => links.join("\n    ")));
  for (const post of entries) {
    page(post.path, `
    <a class="back" href="../">← Bubble</a>
    <article>
      <header>
        <h1>${escape(post.title)}</h1>
        ${dates(post)}
      </header>
      ${post.body}
    </article>
    <footer><a class="back" href="../../">A Nejati’s blog</a></footer>`, post);
  }
}

rmSync("public", { recursive: true, force: true });
cpSync("static", "public", { recursive: true, filter: src => !basename(src).startsWith(".") });
for (const file of ["dist/katex.min.css", "dist/fonts", "LICENSE"]) {
  cpSync("node_modules/katex/" + file, "public/math/" + basename(file), { recursive: true });
}
research(collection("posts"));
bubble(collection("bubble"));
