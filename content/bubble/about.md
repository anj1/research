+++
title = "About Bubble"
+++

You may have looked at foam in a sink or a bathtub and thought, "It's just a bunch of little spheres." But when you look closer, you see that only an isolated bubble, or one floating in a very wet foam, is close to a sphere. As foam drains, the bubbles squash against each other into polyhedra. You get something that looks like a lot of little cells. But wait, you notice, the faces aren't flat, they're a little curved. Why is that? What determines the shape?

I got interested in this when observing foam growing in a pot of rice. Turns out this was a rabbithole, and by reading this you may also fall down the hole.

<p align="center">
<img src="./potrice.jpg" alt="Pot of Rice" width="320" class="center-img">
</p>

# 2 dimensions

There's benefits to considering the problem in 2D. One is that the mathematics becomes a bit easier. Another is that it's easier to visualize. You can also build physical models for 2d bubbles, by taking 3d bubbles and squashing them [between glass plates](https://www.lrsm.upenn.edu/art/bubbles/). The below is a real image:

<p align="center">
<img src="./Durian_bubbles-300x300.jpg" alt="Bubbles between glass plates" width="320" class="center-img">
</p>

If you solve the mathematics, you see the mess follows very strict rules. Walls always meet in threes, at 120 degrees. Each wall is an arc of a circle, and how much it curves depends on the difference in pressure between the bubbles on either side. And each bubble has a certain amount of air in it, so it has to take up a certain amount of room.

# Simulation 

The rules are individually simple, and simple to satisfy, but the picture gets complicated when they all have to be true everywhere at once. If you move a corner, you've changed the area of three bubbles, so their pressures have to change, which bends their walls, which messes up the angles at all the other corners. Trying to fix that angle runs into the same circular problem. Real bubbles sort this out automatically and find equilibrium.

To simulate, we start simple: we just scatter  some random points in a square and give each point the region closest to it (the [Voronoi diagram](https://fbellelli.com/posts/2021-07-08-the-fascinating-world-of-voronoi-diagrams/)). This gives you something that looks a *little* like foam but is wrong: the walls are straight and the angles are weird.

<p align="center">
<img src="./unnamed-chunk-2-1.png" alt="Voronoi diagram" width="320" class="center-img">
</p>

We can 'relax' this iteratively by small corrections. Bubbles have their pressure adjusted based  on if they're too big or too small. And then corners move in the net direction their edges pull them. When the three pulls cancel out, the angles are 120 degrees, and that corner is happy.

In effect, we're solving a [differential equation](https://olewitthansen.dk/Physics/differential_equations_of_physics.pdf). 

Sometimes you have *topology changes*: a wall shrinks to almost nothing, and then the bubbles swap neighbours. The two that were touching come apart, and the two at the ends of the wall get pushed together. Real foams do this too, and I think it's my favourite part, because nobody is telling the foam as a whole how to arrange itself. It just keeps shuffling until everything fits.

# Coarsening 

There's an interesting phenomenon with soap bubbles, which in the 20th century captured the attention of prominent physicists and mathematicians. Over hours, gas leaks from the small bubbles into the big ones, so the big ones grow and the small ones vanish. Something similar happens to the grains inside a lump of metal, and the math is similar too, but it's a lot easier to watch with a flashlight and some soap. My simulation doesn't do this part. Its bubbles keep the air they started with and just settle.

The infamous John von Neumann studied this and provided an explanation <todo> 

# Similarities

You see a lot of similarity with other cellular structures, like grains in metals,

<p align="center">
<img src="./grains.jpg" alt="Grains in Metal" width="320" class="center-img">
</p>

crystal structures and discontinuities,

<p align="center">
<img src="./images.jpg" alt="Crystal Discontinuities" width="320" class="center-img">
</p>

plant cells,

<p align="center">
<img src="./plantcells.jpg" alt="Plant Cells" width="320" class="center-img">
</p>

and many others.


# Why it's this page

I love the combination of physics, differential equations, systems finding equilibrium even through discontinuous changes (topology changes), systems finding energy minima (like minimal surfaces), and when the solutions to a lot of different problems ultimately take the form of the same mathematics, and similar solutions.

Which is why this site (Bubble) is how I'm presenting my collection of scattered, disconnected short pieces on various ideas. For longer articles, visit the [research blog](../../posts/).

Each title on the [Bubble homepage](../) sits inside a simulated soap bubble. The bubble share walls that curve as the pressure changes. Move the pointer over a bubble to watch its neighbours make room for it.

You can pop some of the bubble. Look for a crosshair, or open the Bubble menu to try a different pattern and change the pressures.
