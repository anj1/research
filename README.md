This is a Hugo site.

What the repo expects:
- Theme: `typo` from [`.gitmodules`](/home/alireza/prj/research/.gitmodules)
- Viewer assets: `static/splat-viewer` from [`.gitmodules`](/home/alireza/prj/research/.gitmodules)
- Build target: Hugo `extended` `0.148.x`, per [`.github/workflows/deploy.yml`](/home/alireza/prj/research/.github/workflows/deploy.yml)
- Site config: [`hugo.toml`](/home/alireza/prj/research/hugo.toml)

Build and run locally:

```bash
git submodule update --init --recursive
hugo version   # should be an extended build, ideally 0.148.x or newer
hugo server
```

If you want to match CI more closely:

```bash
HUGO_ENV=production hugo --gc --minify
hugo server -D
```

Notes:
- The `public/` directory is the generated output.
- In this checkout, the submodule directories exist but are empty, so `git submodule update --init --recursive` is the first required step.
- If you do not have Hugo installed, install the `extended` flavor. The site/workflow is built around that variant.

If you want, I can also give you the exact install command for your OS.