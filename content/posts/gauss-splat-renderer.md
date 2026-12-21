+++
title = 'Hacking Together the Fastest WebGL2 Gaussian Splat Renderer'
date = 2025-09-07T01:38:00-00:00
author = "A Nejati"
edited = 2026-12-20
description = "Sorting and rendering millions of Gaussian splats on the GPU using WebGL2."
draft = false
math = true
+++

[Gaussian Splats](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) are becoming really popular for computer graphics. You can do photorealistic rendering in a way that wasn't really possible before and you can use a lot of machine learning methods for things like learning scenes and generating new scenes. But compared to traditional (polygon) based rendering, there's a tradeoff: you need to process, sort, and render a lot more primitives (millions of splats) in real time.

The official paper used a CUDA-based renderer, which is fast, which can't (easily) run across different devices. I wanted to build something that achieve real-time performance on basically any machine with a modern browser. That meant figuring out how to do the heaviest part (the sorting) entirely on the GPU using web-standard APIs.

So a while ago, [I built a WebGL2 renderer](https://github.com/PanverseRobotics/portality-web-viewer) that does exactly that. The core idea is to perform the entire per-frame sort on the GPU. This involves sorting millions of splats, so a fast algorithm is necessary. I'm using a bitonic sorting network implemented in fragment shaders. You can try the final renderer your browser [here!](../../splat-viewer/?camera=-1.4896482414801953%2C3.390495575032005%2C-0.7877998849693162&lookAt=-0.39199591430028635%2C1.6863556266639323%2C1.3527185719665666&up=-0.02041277475655079%2C-0.7872545123100281%2C-0.6162927746772766&download=true&url=https://anj1-splats.s3.us-east-1.amazonaws.com/nike.splat) (move mouse around to rotate and interact)

Here’s the breakdown of the tech stack and some of the tricks I used.

1.  Platform: The choice of WebGL2 which turned out to be the right tool over say WebGL1.
2.  Geometry: How we can actually make the rasterizer think each splat is just a single vertex, optimizing geometry pipeline transformations.
3.  Sorting: I'll dive deep into the bitonic sort implementation which is the heart of the renderer.
4.  Hacks: We needed to 'cleverly' use WebGL2 features to efficiently shuffle data around, for example Multiple Render Targets.

Let's get into the platform choice first.

## WebGL2

When you're building for the web, you've got a few graphics APIs to choose from: WebGL and WebGL2, for example, and also a more compute-oriented API which is WebGPU.

WebGPU is obviously the future. It has proper compute shaders which would make a GPGPU task like this much more straightforward to implement. But I was building a product, and browser support for WebGPU just wasn't (and still isn't quite) there yet. WebGL1 has the best support but it's based on OpenGL ES 2.0 and is missing fundamental features for compute work.

So, WebGL2 was a good middle ground choice. As of when I was writing the library it had 97%+ browser support. It's based on OpenGL ES 3.0, which added just enough GPGPU-friendly features to make this project possible.

### GPGPU with a graphics library

WebGL has certain safeguards preventing running arbitrary code, so to do general comptuation you need to dump all your data into textures and then run fragment shaders to process it, rendering the output to another texture.

WebGL1 makes this painful because it mostly just supports 8-bit-per-channel textures (like `RGBA8`). To store a 32-bit float, you have to manually encode it into a single pixel (as a 32 bit float) then decode it back in the shader. This is unnecessarily slow. It would be better if we could natively support floats. WebGL2 fixes this with native support for better texture formats.

* [Float Textures](https://webgl2fundamentals.org/webgl/lessons/webgl-data-textures.html): Interestingly, WebGL2 supports textures RGBA textures with fully 32-bit float channels, as `R32F`, `RGBA32F`. I use these to store all the splat data: positions, colors, and also covariance matrices.

* Integer Textures: We also need to support integer indices for the shuffling operation. Ideally we want native integer support. As with floats, WebGL2 supports 32-bit unsigned integer textures: `R32UI`, `RG32UI`. My sorting kernels use `usampler2D` to read these index maps directly.

### GLSL 3.00 ES

With WebGL2 you also get support for GLSL 3.00 ES shader language features:

* `texelFetch`: This function lets you read from a texture using integer coordinates (e.g., `texelFetch(myTexture, ivec2(10, 5), 0)`). This is how you do array-style lookups. In contrast, the old `texture2D` function uses normalized `[0, 1]` coordinates, which makes raw data manipulation awkward. To make things worse, it is subject to filtering (like bilinear filtering) which can mess up integer values.
* Bitwise Operators: My bitonic sort implementation is built on bitwise operations (`^` for XOR, `&` for AND). You can see it in the kernel code: `uint l = idx ^ uStepj;`. This is a core part of the sorting logic. These operators are native in GLSL 3.00 ES.
* Multiple Render Targets (MRTs): As I mentioned before, efficiency relies on this feature. To make things fast we want to write to as many textures as possible in a single shader pass. MRTs make this possible. After sorting, we use MRTs to reorder all the splat attribute textures (which contain positions, colors, etc.) in one go. We'll explore in detail later.

GPUs can offer a lot of power if harnessed correctly, and most users (even mobile users!) will have one, so it makes sense to use them efficiently. I wasn't initially sure if this was truly possible with WebGL2 (or WebGPU would be needed) but it turns out it is.

## Geometry

So we've established that all our splat data, which is position, rotation (as a quaternion or covariance matrix), scale, color, and opacity, lives in textures on the GPU. The next step is to tell the GPU how to draw them.

For the first approach I tried using quads (two triangles) for every single splat. This worked ok initially but it started to choke after a few thousand splats. I wanted to target at least a million splats for a typical scene on reasonable hardware. This would mean pushing 4 million vertices through the pipeline. It would be better if we could push just 1 million, one for each splat.

The solution is to slightly abuse the **`gl.POINTS`** primitive type. Instead of sending triangles or lines, we just send a giant list of single vertices. Each vertex represents the 3D center of a Gaussian splat. For a scene with 1 million splats, we create a vertex buffer with exactly 1 million positions, and not 4 million.

But wait, you say. A point is just a point. A single pixel. Well, in WebGL, that's not exactly true! WebGL decouples a *screen* pixel from a *graphics* pixel. A graphics pixel can be large, arbitrarily large actually. We can abuse this to cover the splat's projected area on the screen. These are called "point sprites" and we can get the job done using only a vertex and fragment shader.

In the vertex shader, we do the standard 3D projection to get the splat's center position on the screen. But in addition: Based on the splat's 3D covariance and its distance from the camera, we calculate how big it *should* appear on the screen in pixels. We then write this pixel size to a "built-in" variable `gl_PointSize`. Then when the GPU's rasterizer sees `gl_PointSize`, it creates a screen-aligned square of fragments, with a width and height equal to `gl_PointSize`. So, we've effectively expanded our point into a quad without a geometry shader.

Now, the fragment shader runs for every fragment (pixel) inside that square. How do we know which part of the splat we're drawing? For this the GPU gives us another variable: `gl_PointCoord`. This is a `vec2` that gives us the local coordinate within the point sprite, ranging from `(0,0)` at the top-left to `(1,1)` at the bottom-right.

From the fragment shader's perspective, the square point is really just the same as a quad that always faces the screen. You can actually use much of the same code! We just calculate the 2D Gaussian function based on the coordinate (taking into account rotation and such). We also use `discard` to throw away fragments outside the ellipse.

This pipeline that we just described uses a vertex shader then a fragment shader. It provides us with some useful properties. Sending a single vertex per splat is much more efficient. We need to be able to produce a custom shape and color, and we can do this in the fragment shader. The fragment shader gets the various splat attributes from the vertex shader as varyings. These are textures, which we look up using `gl_VertexID`.

This setup is the basic way the renderer works. There's a big issue here though which drives most of the design (and most of the inefficiency especially if implemented incorrectly): Splats are transparent, **so if they're not drawn back-to-front, it looks incorrect**. Unfortunately there's no way around this. With opaque polygons you can do a bunch of tricks to avoid this. Not splats. In the next section I'll describe how we can efficiently sort millions of splats per frame.

## Full-Scene GPU Bitonic Sort

When I was writing my renderer, most other web renderers sorted the splats on the CPU. Even with an optimized `Array.prototype.sort()`, this is quite slow. A major problem is data transfer: the depth values are on the GPU, so they have to be read back to the CPU, sorted, and then sent back to the GPU. This can stall the pipeline and especially for millions of values it's slow.

The original gaussian splatting code sorted on the GPU. It used custom CUDA functions, and we can't use those in WebGL2.

Normal sorting algorithms like quicksort or mergesort dont really work well on the GPU. They use recursion and they branch depending on the data. This type of pattern doesn't translate well to GPUs. I decided to use bitonic sort. Its a sorting *network*; it does a fixed set of comparisons which don't depend on the input data. I don't want to go over the full algorithm here, there's already excellent writeups [elsewhere](https://dl.acm.org/doi/10.5555/1882792.1882841). But in brief, it alternates comparisons and swaps. Conditional swaps dont' require branching and are "cheap" to do on the GPU.

Bitonic sort actually has worse time complexity on a serial machine ($O(n \log^2 n)$). Compare this to $O(n \log n)$ for Mergesort (or the average time of quicksort), but since we're doing it on a parallel machine, it takes less time overall.

The bitonic kernel is implemented as a fragment shader that loads the entire 1D list of splats as a "2D" texture, does one sorting step, then writes the results back. Doing a pre-determined set of sorting steps sorts the entire list. As far as I'm aware, there's no open source implementation of bitonic sort on WebGL2, so mine is the first.

### Ping-Ponging Textures

One subtlety here is that you can't read from and write to the same texture in a single draw call. We use a technique called "ping-ponging" or "double-buffering", which swaps between two textures, `A` and `B`.

1. Read from `A`, run the compare-and-swap logic, and write the results to `B`.
2. Read from `B`, run the next stage of logic, and write the results back to `A`.

This is what the `pipeline.bitKer`) part is doing in my  code.

<!--
## The Final Trick: Permuting Data with MRTs

So, we've got our sorted index map. It's a texture where each pixel tells us the original index of the splat that *should* be drawn at this position in the sorted sequence. For example, the pixel at `(0,0)` might contain the index `1,234,567`, meaning the splat that was originally at index 1,234,567 is the furthest from the camera and should be drawn first.

How do we use this map?

The most straightforward way would be to pass this index map to our final rendering shader. In the vertex shader, for the splat we're about to draw (say, `gl_VertexID = 0`), we would first read the index map at coordinate `0` to get the real data index (`1,234,567`). Then, we'd use *that* index to go and fetch the splat's position, color, and covariance data from our main data textures.

This is called an **indirect** or **dependent texture read**. And it's a performance killer. The GPU has to wait for the result of the first texture read (from the index map) before it even knows the memory address of the data it needs for the second read. This creates stalls in the pipeline and kills the GPU's ability to hide memory latency. It works, but it's not fast.

### The Permutation Pass: A Better Way

To achieve maximum performance, we need to eliminate that indirect lookup in the final, hot rendering loop. The solution is to add one more step before rendering: a full **permutation pass**.

The idea is to create a brand new set of splat attribute textures that are already physically sorted. We'll have `sortedPositions`, `sortedColors`, `sortedCovariances`, and so on. The splat data at index `0` of these textures will be for the furthest splat, index `1` for the second furthest, and so on.

Once we have these sorted textures, the final rendering pass becomes dead simple and blazing fast. The vertex shader for `gl_VertexID` can just read directly from `sortedPositions[gl_VertexID]`, `sortedColors[gl_VertexID]`, etc. All memory access is linear and predictable, which is exactly what the GPU loves.

But a permutation pass sounds expensive. We have to read from the index map, then read from all our original attribute textures, and write out to a whole new set of attribute textures. Doing that sequentially would involve one pass to create `sortedPositions`, a second pass for `sortedColors`, and this would be slow.

### Multiple Render Targets (MRTs)

This is where that final WebGL2 superpower comes into play: **Multiple Render Targets (MRTs)**. MRTs allow a single fragment shader to write to several different output textures at the same time.

I created a single permutation kernel (`createTexturePermuteKernel` in the code) that does the following in one draw call:

1.  The kernel is set up to output to multiple textures simultaneously (`layout(location = 0) out vec4 outPosition; layout(location = 1) out vec4 outColor;`... etc.).
2.  For each pixel it's processing, it first does a single read from the sorted index map to find out which original splat's data it needs to grab.
3.  It then reads the position, color, and covariance for that splat from all the original (unsorted) attribute textures.
4.  Finally, it writes the position data to the first output texture, the color data to the second, the covariance to the third, and so on.

By using MRTs, we re-order all of our splat data in a single, efficient pass.
-->

### The Full Pipeline

Putting this all together, we have:

1. The Depth Pass: Calculate the camera-space depth for every splat. This is fast (O(n)). This is stored in a texture.
2.  Sort: This is the most expensive pass. We execute the bitonic sort.
3.  Permute: Once we know the correct order, a single draw call using the MRT kernel generates a new, fully-sorted set of splat attribute textures.
4.  Render Pass: This is where the fun stuff happens. We draw our `gl.POINTS` and the shaders read linearly from the sorted textures. No permutation or out-of-order reading happens here, so it's very fast.

Essentially, this combination of a GPU-native sorting network and an efficient MRT-based permutation pass is what drives the renderer.

There's a lot of little optimizations I didn't talk about here, for example you don't necessarily have to do the sort every frame, especially if the camera isn't moving or only moving very slowly. You can sort adaptively, only sorting fully every n frames, and either not sorting or doing partial sorts every frame. There's a small number of artifacts but they're usually not noticeable.

By tweaking and tuning various things, I was able to get real time performance for millions of splats! This even surprised me a bit, as I wasn't sure this was possible before doing it.
