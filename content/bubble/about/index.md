+++
title = "About Bubble"
math = true
+++

You may have looked at foam in a sink or a bathtub and thought, "It's just a bunch of little spheres." But when you look closer, you see that only an isolated bubble, or one floating in a very wet foam, is close to a sphere. As foam drains, the bubbles squash against each other into polyhedra. You get something that looks like a lot of little cells. But wait, you notice, the faces aren't flat, they're a little curved. Why is that? What determines the shape?

I got interested in this when observing foam growing in a pot of rice. Turns out this was a rabbithole, and by reading this you may also fall down the hole.

![Pot of Rice](img/potrice.jpg)

## 2 dimensions

There's benefits to considering the problem in 2D. One is that the mathematics becomes a bit easier. Another is that it's easier to visualize. You can also build physical models for 2d bubbles, by taking 3d bubbles and squashing them [between glass plates](https://www.lrsm.upenn.edu/art/bubbles/). The below is a real image:

![Bubbles between glass plates](img/Durian_bubbles-300x300.jpg)

If you solve the mathematics, you see the mess follows very strict rules. Walls always meet in threes, at 120 degrees. Each wall is an arc of a circle, and how much it curves depends on the difference in pressure between the bubbles on either side. And each bubble has a certain amount of air in it, so it has to take up a certain amount of room.

## Simulation 

The rules are individually simple, and simple to satisfy, but the picture gets complicated when they all have to be true everywhere at once. If you move a corner, you've changed the area of three bubbles, so their pressures have to change, which bends their walls, which messes up the angles at all the other corners. Trying to fix that angle runs into the same circular problem. Real bubbles sort this out automatically and find equilibrium.

To simulate, we start simple: we just scatter  some random points in a square and give each point the region closest to it (the [Voronoi diagram](https://fbellelli.com/posts/2021-07-08-the-fascinating-world-of-voronoi-diagrams/)). This gives you something that looks a *little* like foam but is wrong: the walls are straight and the angles are weird.

![Voronoi diagram](img/unnamed-chunk-2-1.png)

We can 'relax' this iteratively by small corrections. Bubbles have their pressure adjusted based  on if they're too big or too small. And then corners move in the net direction their edges pull them. When the three pulls cancel out, the angles are 120 degrees, and that corner is happy.

In effect, we're solving a [differential equation](https://olewitthansen.dk/Physics/differential_equations_of_physics.pdf). 

Sometimes you have *topology changes*: a wall shrinks to almost nothing, and then the bubbles swap neighbours. The two that were touching come apart, and the two at the ends of the wall get pushed together. Real foams do this too, and I think it's my favourite part, because nobody is telling the foam as a whole how to arrange itself. It just keeps shuffling until everything fits.

## Coarsening 

There's an interesting phenomenon with soap bubbles, which in the 20th century captured the attention of prominent physicists and mathematicians. Over hours, gas leaks from the small bubbles into the big ones, so the big ones grow and the small ones vanish. Something similar happens to the grains inside a lump of metal, and the math is similar too, but it's a lot easier to watch with a flashlight and some soap. My simulation doesn't do this part. Its bubbles keep the air they started with and just settle.

The infamous John von Neumann studied this and provided an explanation. The metallurgist Cyril Stanley Smith had been using soap froth between glass plates as a stand-in for the grains in a metal, and in 1952, in a comment on Smith's paper, von Neumann worked out how fast each bubble should grow or shrink. Bizarrely, the answer depends only on how many sides the bubble has, and the argument for it is short enough to give here.

Gas seeps through a wall at a rate proportional to the difference in pressure across it. This pressure difference is also what causes the wall to be curved. So if you add up how much the walls curve, all the way around a bubble, you can calculate how fast a bubble loses gas.

Trace the inside wall of bubble, following its walls. By the time you get back to where you started, you've turned through 360 degrees. Each corner turns you by 60 degrees, since the walls meet at 120 degrees there, so a bubble with $n$ corners gets $60n$ degrees of turning from its corners alone. The curved walls have to make up the rest, which is $360 - 60n = 60(6 - n)$ degrees. So the bubble loses gas at a rate proportional to $6 - n$, which is von Neumann's law:

$$\frac{dA}{dt} = k\,(n - 6)$$

Here $A$ is the bubble's area, $n$ is its number of sides, and $k$ is a constant that depends on the gas and the soap film.

The result is that six-sided bubbles stay the same size, bubbles with five or fewer sides shrink, and those with more sides grow. 

As a bubble shrinks its walls get shorter. At some point the bubble swaps neighbors just like in the simulation (called a T1 transition). With each swap the bubble loses a side, and so loses gas faster. We eventually get to a triangle, and then the triangle shrinks to a point and vanishes, leaving a single three-way corner where it used to be (a T2).

In 1956 W. W. Mullins showed that the same law holds for the grains in a metal, where the boundaries move because atoms hop across them, so it's often called the von Neumann–Mullins law. Doing the same thing in 3D turned out to be much harder, since there a bubble's growth isn't just a matter of counting its faces, and the exact version was only [found in 2007](https://www.science.org/content/article/solution-bubble-puzzle-pops-out), by Robert MacPherson and David Srolovitz.

## Similarities

You see a lot of similarity with other cellular structures, like grains in metals,

![Grains in Metal](img/grains.jpg)

crystal structures and discontinuities,

![Crystal Discontinuities](img/images.jpg)

plant cells,

![Plant Cells](img/plantcells.jpg)

and many others.


## Why it's this page

I love the combination of physics, differential equations, systems finding equilibrium even through discontinuous changes (topology changes), systems finding energy minima (like minimal surfaces), and when the solutions to a lot of different problems ultimately take the form of the same mathematics, and similar solutions.

Which is why this site (Bubble) is how I'm presenting my collection of scattered, disconnected short pieces on various ideas. For longer articles, visit the [research blog](../../posts/).

Each title on the [Bubble homepage](../) sits inside a simulated soap bubble. The bubble share walls that curve as the pressure changes. Move the pointer over a bubble to watch its neighbours make room for it.

You can pop some of the bubble. Look for a crosshair, or open the Bubble menu to try a different pattern and change the pressures.
<!--
## Patterns to try

The Bubble menu, at the top right of the [Bubble homepage](../), has a list of starting patterns, and each one shows off something foams do. At the bottom of the menu, the State panel keeps count of the neighbour swaps (the T1 number) and draws a histogram of how many sides the bubbles have. The Replay button runs the relaxation again from the start.

The default, *Random foam*, starts from a scattered-points diagram like the one above, with corners about 30 degrees away from 120 on average, and relaxes until they're off by a few hundredths of a degree, usually with a handful of neighbour swaps along the way. Tick *Show starting (power) diagram* to see the original straight walls in red on top of the finished foam. If you colour it by pressure and then by number of sides, the two pictures look a lot alike, because the high-pressure bubbles are mostly the ones with fewer than six sides. Turn up *Polydispersity*, which sets how much the sizes vary, and you'll also see that the bigger bubbles tend to have more sides. Frederic Lewis noticed the same thing in 1928 in the skin cells of cucumbers, and it's known as [Lewis' law](https://en.wikipedia.org/wiki/Lewis%27_law).

*Honeycomb* is the opposite case. Straight-walled hexagons with 120-degree corners already satisfy every rule, so away from the title bubbles almost nothing moves. The honeycomb is also the most economical way to divide a flat surface into equal areas, using the least total length of wall. People suspected this for about two thousand years, but it was only [proved in 1999](https://en.wikipedia.org/wiki/Honeycomb_theorem), by Thomas Hales. The title bubbles are much bigger than the rest and have many more than six sides, so by von Neumann's counting their walls have to cave in, and a lot of the bubbles around them make up for it by having only five sides. Switch *Colour* to *by number of sides* and those show up in orange.

In *Hex | square*, a square grid sits next to a hexagonal one. Four walls meet at every corner of a square grid, which breaks the rule that walls meet in threes (one of [Plateau's laws](https://en.wikipedia.org/wiki/Plateau%27s_laws), after the Belgian physicist Joseph Plateau, who worked out the rules for soap films in the 19th century). Splitting a four-way corner into two three-way corners with a short new wall between them always reduces the total length of wall, but the split can go either way. So the square half turns into a jumble of five-, six- and seven-sided bubbles, with dozens of neighbour swaps along the way, while the hexagonal half hardly changes.

The tiling in *Octagons & squares* is one you've probably seen on a bathroom floor. With straight walls the squares have 90-degree corners, so they bulge outwards until their corners open up to 120 degrees. The same counting as in von Neumann's argument tells you by how much: a four-sided bubble's walls need to turn by $60 \times (6 - 4) = 120$ degrees in total, so each side bends by 30. The octagons need 120 degrees of turning the other way, and they get all of it from the four walls they share with squares, so the walls between two octagons stay straight. In a real foam, the squares would then slowly leak their gas into the octagons and disappear.

For *Crystal flaws*, the honeycomb has two deliberate mistakes in it, and the bubbles are coloured by number of sides (orange for five, blue for seven). Near the bottom there's a pair of dislocations. Between them a row of bubbles has slipped over by one place, and at each end of the slip a five-sided bubble touches a seven-sided one, which is what a dislocation looks like in a two-dimensional hexagonal crystal. On the left there's a vacancy, a single missing bubble. Its neighbours close over the gap, and after a few swaps they settle into an eight-sided bubble with two five-sided ones next to it. In 1947 Lawrence Bragg and John Nye made a model of a crystal from a [raft of tiny identical bubbles](https://en.wikipedia.org/wiki/Bubble_raft) floating on soapy water, with each bubble standing in for an atom, and their photos show the same kinds of flaws.

*Grain boundary* has two honeycomb crystals, turned about 22 degrees relative to each other, meeting along two vertical seams (one down the middle, and one at the left and right edges, since the foam wraps around). The seams end up lined with five–seven pairs. Grain boundaries in graphene, a single sheet of carbon atoms arranged in a honeycomb, look much like this, with rows of five- and seven-sided rings.

Both *Fine / coarse bilayer* and *Size gradient* put small bubbles next to big ones. The small ones are at higher pressure, for the same reason a small soap bubble on its own is at a higher pressure than a big one (its tighter curve takes more pressure to hold up), so the walls between small and big bubbles bow into the big ones. Along the join in the bilayer, the small bubbles end up with five sides and the big ones with seven, which fits von Neumann's counting: the big bubbles' walls cave in and the small ones' bulge out.

In a real foam, a bubble pops when one of its walls breaks, and it merges with the bubble on the other side. Popping one here works differently. Its air is pushed into its neighbours over about a fifth of a second, and as it shrinks it loses walls in neighbour swaps until it's a triangle, which then collapses into a single corner, the same T2 as in a coarsening foam, only much faster.

Whatever pattern you pick, the bubbles have exactly six sides on average. The foam wraps around at the edges of the screen, so it has no boundary, and for a network like that, where every corner joins three walls, Euler's formula says there are exactly three walls and two corners per bubble. Each wall is shared by two bubbles, which makes six sides per bubble on average. So every five-sided bubble has to be balanced by a seven-sided one somewhere, or by a big bubble with lots of sides. It's also why von Neumann's law never creates or destroys gas, since the shrinking bubbles lose exactly what the growing ones gain.

The *Wetness* slider under Look rounds off the corners. In a real foam, liquid collects in the corners where walls meet and forms small curved triangles called Plateau borders, which get bigger the wetter the foam is. In the simulation that's only in the drawing, and the foam itself is perfectly dry, with walls of zero thickness.-->
