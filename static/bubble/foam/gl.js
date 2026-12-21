// GPU version of render(): the same implicit field, evaluated per pixel in a
// WebGL2 fragment shader.
//
//   arcs  RGBA32F, 2 texels per arc: (ax, ay, bx, by), (cx, cy, R, o)
//   bins  RG32UI, one texel per spatial bin: (start, count) into idx
//   idx   R32UI, the arc indices of every bin, back to back
//   tint  RGBA8, cell colours painted with Canvas2D
//
// The CPU and GPU renderers share the same spatial bins.
import { W, H } from "./domain.js";
import { arcBins } from "./arcs.js";
const VS = `#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }`;
const FS = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform sampler2D uArcs;
uniform usampler2D uBins;
uniform usampler2D uIdx;
uniform sampler2D uTint;
uniform vec2 uRes;      // pixels
uniform vec2 uWorld;    // W, H
uniform float uBs;      // bin size (world units)
uniform ivec2 uNb;      // bins in x, y
uniform float uW, uWet, uPixelSize, uCut, uCore2, uReach;
out vec4 outColor;
const vec3 NAVY = vec3(16.0, 55.0, 93.0) / 255.0, TEAL = vec3(5.0, 100.0, 122.0) / 255.0;
const vec3 AQUA = vec3(109.0, 184.0, 187.0) / 255.0;
const vec3 HIGHLIGHT = vec3(246.0, 247.0, 239.0) / 255.0;

vec4 arcT(uint i, int k) { int t = int(i) * 2 + k; return texelFetch(uArcs, ivec2(t & 1023, t >> 10), 0); }

float arcDist(uint i, vec2 p) {
  vec4 a = arcT(i, 0), b = arcT(i, 1);
  if (b.z == 0.0) {
    vec2 d = a.zw - a.xy;
    float t = clamp(dot(p - a.xy, d) / dot(d, d), 0.0, 1.0);
    return length(p - a.xy - t * d);
  }
  vec2 v = p - b.xy, A = a.xy - b.xy, B = a.zw - b.xy;
  float ca = A.x * v.y - A.y * v.x, cb = v.x * B.y - v.y * B.x;
  bool inWedge = b.w > 0.0 ? (ca >= 0.0 && cb >= 0.0) : (ca <= 0.0 && cb <= 0.0);
  if (inWedge) return abs(length(v) - b.z);
  return min(length(p - a.xy), length(p - a.zw));
}

void main() {
  vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);   // pixel centre, y down
  vec2 u = uWorld / uRes;
  vec2 p = px * u;
  ivec2 bc = clamp(ivec2(p / uBs), ivec2(0), uNb - 1);
  uvec2 bin = texelFetch(uBins, bc, 0).xy;
  float dmin = 1e9, sum = 0.0;
  for (uint q = 0u; q < bin.y; q++) {
    uint j = bin.x + q;
    uint i = texelFetch(uIdx, ivec2(int(j & 4095u), int(j >> 12)), 0).x;
    float d = arcDist(i, p);
    dmin = min(dmin, d);
    if (d < uCut) sum += exp(-d / uWet);
  }
  vec3 c = texture(uTint, px / uRes).rgb;
  if (dmin > uReach) { outColor = vec4(c, 1.0); return; }
  float sm = sum > 0.0 ? -uWet * log(sum) : dmin;   // smooth-min of the distances
  float f = sm - uW;                                 // > 0 in cells, < 0 in borders
  float inside = 1.0 / (1.0 + exp(-f / (0.7 * uPixelSize)));
  float q2 = dmin / uW;
  // border: navy, glowing teal along the films, with a thin aqua core
  vec3 border = mix(NAVY, TEAL, 0.85 * exp(-9.0 * q2 * q2));
  border = mix(border, AQUA, 0.75 * exp(-(dmin * dmin) / uCore2));
  // cell edge: a pale highlight right at the edge, an aqua wet shadow just inside
  float r1 = f / (1.5 * uPixelSize + 0.1 * uW), r2 = (f - 0.5 * uW) / (0.12 * uW + uPixelSize);
  c = mix(c, AQUA, 0.35 * exp(-r2 * r2));
  c = mix(c, HIGHLIGHT, 0.5 * exp(-r1 * r1));
  outColor = vec4(mix(border, c, inside), 1.0);
}`;
export class GLRenderer {
    gl;
    prog;
    tex;
    loc = {};
    /** Returns null if WebGL2 (or the shader) isn't available, so the caller can fall back to the CPU. */
    static create(canvas) {
        const gl = canvas.getContext("webgl2", { powerPreference: "low-power", antialias: false, depth: false, stencil: false, premultipliedAlpha: false });
        if (!gl)
            return null;
        try {
            return new GLRenderer(gl);
        }
        catch (e) {
            console.warn("WebGL2 renderer unavailable:", e);
            return null;
        }
    }
    constructor(gl) {
        this.gl = gl;
        const sh = (type, src) => {
            const s = gl.createShader(type);
            gl.shaderSource(s, src);
            gl.compileShader(s);
            if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
                throw new Error(gl.getShaderInfoLog(s) || "shader");
            return s;
        };
        const prog = gl.createProgram();
        gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
        gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
        gl.linkProgram(prog);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
            throw new Error(gl.getProgramInfoLog(prog) || "link");
        this.prog = prog;
        gl.useProgram(prog);
        // one triangle covering the viewport
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        const at = gl.getAttribLocation(prog, "pos");
        gl.enableVertexAttribArray(at);
        gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
        for (const n of ["uArcs", "uBins", "uIdx", "uTint", "uRes", "uWorld", "uBs", "uNb", "uW", "uWet", "uPixelSize", "uCut", "uCore2", "uReach"])
            this.loc[n] = gl.getUniformLocation(prog, n);
        const mk = (unit, name, linear = false) => {
            const t = gl.createTexture();
            gl.activeTexture(gl.TEXTURE0 + unit);
            gl.bindTexture(gl.TEXTURE_2D, t);
            const f = linear ? gl.LINEAR : gl.NEAREST;
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, f);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.uniform1i(this.loc[name], unit);
            return t;
        };
        this.tex = { arcs: mk(0, "uArcs"), bins: mk(1, "uBins"), idx: mk(2, "uIdx"), tint: mk(3, "uTint", true) };
        gl.activeTexture(gl.TEXTURE3);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([224, 226, 213, 255]));
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    }
    /** Draw into the canvas at rx × ry pixels. `tint` holds the cell colours (y down). */
    render(A, look, rx, ry, tint) {
        const gl = this.gl, { w, wet } = look;
        const canvas = gl.canvas;
        if (canvas.width !== rx || canvas.height !== ry) {
            canvas.width = rx;
            canvas.height = ry;
        }
        const u = look.pixelSize, cut = w + 5 * wet + 2 * u, core2 = (0.9 * u + 0.06 * w) ** 2;
        // Include the inner shadow even with very wide, dry films.
        const reach = Math.max(cut, 1.5 * w + 3 * (0.12 * w + u));
        // arcs
        const n = Math.max(1, A.n), ah = Math.ceil((2 * n) / 1024);
        const arcs = new Float32Array(1024 * ah * 4);
        for (let i = 0; i < A.n; i++) {
            const o = 8 * i;
            arcs[o] = A.ax[i];
            arcs[o + 1] = A.ay[i];
            arcs[o + 2] = A.bx[i];
            arcs[o + 3] = A.by[i];
            arcs[o + 4] = A.cx[i];
            arcs[o + 5] = A.cy[i];
            arcs[o + 6] = A.R[i];
            arcs[o + 7] = A.o[i];
        }
        const { bs, nbx, nby, bins, idx } = arcBins(A, reach);
        const ih = idx.length / 4096;
        gl.useProgram(this.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.tex.arcs);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1024, ah, 0, gl.RGBA, gl.FLOAT, arcs);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.tex.bins);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32UI, nbx, nby, 0, gl.RG_INTEGER, gl.UNSIGNED_INT, bins);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this.tex.idx);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32UI, 4096, ih, 0, gl.RED_INTEGER, gl.UNSIGNED_INT, idx);
        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, this.tex.tint);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, tint);
        const L = this.loc;
        gl.uniform2f(L.uRes, rx, ry);
        gl.uniform2f(L.uWorld, W, H);
        gl.uniform1f(L.uBs, bs);
        gl.uniform2i(L.uNb, nbx, nby);
        gl.uniform1f(L.uW, w);
        gl.uniform1f(L.uWet, wet);
        gl.uniform1f(L.uPixelSize, u);
        gl.uniform1f(L.uCut, cut);
        gl.uniform1f(L.uCore2, core2);
        gl.uniform1f(L.uReach, reach);
        gl.viewport(0, 0, rx, ry);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
}
