# A Nejati’s blog

The source is Markdown in `content/`. A small Node.js script builds static HTML in `public/`, including the interactive bubble site.

## Preview locally

Use Node.js 22 and npm. Run these commands in the repository root.

```sh
git submodule update --init static/splat-viewer
npm ci
npm run build
python3 -m http.server 8000 --directory public
```

Open [the homepage](http://localhost:8000/) or [bubble](http://localhost:8000/bubble/). Run `npm run build` again after editing. The build replaces `public/` each time. The submodule supplies the Gaussian splat demo.

## Write a post

Add a Markdown file to `content/posts/` for a research article or `content/bubble/` for a short piece. The filename becomes the URL slug. For a post with images, use a directory such as `content/posts/my-article/` containing `index.md` and an `img/` folder. Use relative image paths such as `![Description](img/photo.jpg)`.

Start each post with TOML front matter.

```toml
+++
title = "My article"
date = 2026-12-20
+++
```

- Keep the original `date` and add `edited = 2026-12-20` with the revision date when updating a post.
- Set `math = true` for inline `$...$` and display `$$...$$` math. KaTeX renders the equations during the build.
- Set `draft = true` to skip a post. Optional fields include `author` and `description`.

The build generates the research lists, navigation, RSS feeds, and bubble links from these files. The homepage introduction lives in `content/index.md`. Edit `templates/bubble.html` for the foam controls and `static/bubble/` for the simulation and styling.

GitHub Pages builds and deploys `public/` on pushes to `main`. The canonical, feed, and sharing URLs use the site address in `build.js`.
