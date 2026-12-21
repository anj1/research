import MarkdownIt from "markdown-it";
import mathPlugin from "@vscode/markdown-it-katex";
import katex from "katex";
import Prism from "prismjs";
import "prismjs/components/prism-python.js";

function markdown(math) {
  const md = new MarkdownIt({
    highlight(code, lang) {
      return Prism.languages[lang] ? Prism.highlight(code, Prism.languages[lang], lang) : "";
    },
  });

  if (math) {
    md.use(mathPlugin.default);
    // Older posts escaped subscripts and matrix row breaks for Markdown.
    // Decode only inside math tokens, leaving code samples and prose alone.
    function formula(tex, displayMode) {
      const source = tex.replaceAll("\\_", "_").replaceAll("\\*", "*").replaceAll("\\\\\\\\", "\\\\");
      const tag = displayMode ? "div" : "span";
      return `<${tag} class="math">${katex.renderToString(source, { displayMode })}</${tag}>`;
    }
    md.renderer.rules.math_inline = (tokens, i) => formula(tokens[i].content, false);
    md.renderer.rules.math_block = (tokens, i) => formula(tokens[i].content, true) + "\n";
  }

  md.renderer.rules.heading_open = (tokens, i, opts, env, renderer) => {
    const id = tokens[i + 1].content.toLowerCase().replace(/[^\p{L}\p{N} -]/gu, "").trim().replace(/ +/g, "-");
    tokens[i].attrSet("id", id);
    return renderer.renderToken(tokens, i, opts);
  };
  md.renderer.rules.heading_close = (tokens, i, opts, env, renderer) => {
    if (tokens[i].tag === "h1") return renderer.renderToken(tokens, i, opts);
    const id = tokens[i - 2].attrGet("id");
    return ` <a class="permalink" aria-label="Link to section" href="#${id}">#</a>` +
      renderer.renderToken(tokens, i, opts);
  };
  const image = md.renderer.rules.image;
  md.renderer.rules.image = (tokens, i, ...args) => {
    tokens[i].attrSet("loading", "lazy");
    return image(tokens, i, ...args);
  };
  return md;
}

const plain = markdown(false);
const equations = markdown(true);
export const escape = plain.utils.escapeHtml;

export function render(source, math = false) {
  return (math ? equations : plain).render(source.replace(/<!--[\s\S]*?-->/g, ""));
}
