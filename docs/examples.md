# Examples

The examples come in two families. In optimal transport all of the mass of
the sources goes to the targets. In partial optimal transport a prescribed
amount moves, and the solver chooses which.

Three larger problems run in the browser, as interactive demos:
[Paris to London](paris-london.md),
[from the Earth to a galaxy](earth-galaxy.md) and
[a light show](drone-show.md).

## Optimal transport

All of the mass moves: assignments of points and transport between weighted
clouds.

<div class="grid cards three" markdown>

-   [![Five steps of the morphing of deblais into remblais](examples/thumbnails/morph.jpg){ .no-zoom }](morphing.md)

    **[Morphing two words](morphing.md)**

    100 000 grains of sand travel in straight lines from one word to the
    other: the displacement interpolation of McCann.

-   [![A rocket launch recolored with the colors of a cup of coffee](examples/thumbnails/color-transfer.jpg){ .no-zoom }](color-transfer.md)

    **[Color transfer](color-transfer.md)**

    A photograph takes the colors of another one, each color moving as
    little as possible.

-   [![Stippling of the cameraman picture](examples/thumbnails/stippling.jpg){ .no-zoom }](stippling.md)

    **[Stippling](stippling.md)**

    20 000 dots of ink draw a picture, each dot carrying the same amount of
    ink.

</div>

A fourth script trains [a generative network](generative.md) with the exact
squared Wasserstein-2 distance as its loss.

## Partial optimal transport

A part of the data has no counterpart: earth that is not worth its haul, the
hidden part of a shape, particles that appear or vanish. The page on
[partial transport](partial-transport.md) gives the problem and its options.

<div class="grid cards three" markdown>

-   [![A site with its cuts and fills, the haul of least price, and the distance of the last cubic metre](examples/thumbnails/earthworks.jpg){ .no-zoom }](cut-and-fill.md)

    **[Cut and fill](cut-and-fill.md)**

    How much earth to move on a building site, and how far: the problem of
    Monge, with a spoil heap and a borrow pit.

-   [![A letter R placed on a rotated scan of a part of it, among clutter](examples/thumbnails/registration.jpg){ .no-zoom }](registration.md)

    **[Registration with clutter](registration.md)**

    A shape is aligned with a scan that holds only a part of it, among
    points that belong to nothing.

-   [![The tracks of particles in two vortices, and the price of one more link](examples/thumbnails/particle-tracking.jpg){ .no-zoom }](particle-tracking.md)

    **[Tracking particles that appear and vanish](particle-tracking.md)**

    The detections of two frames are linked at a price per link, and the
    particles without a counterpart stay alone.

</div>

!!! note "Running the scripts"

    The scripts are in the
    [`examples/`](https://github.com/keckj/deblais/tree/main/examples) folder of
    the repository. Each one solves exact transports between two discrete
    measures, weighted point clouds or grids, and draws a figure. They need
    NumPy, Matplotlib and Pillow; the sample pictures come from scikit-image,
    the generative network from PyTorch, the greedy tracker from SciPy. The
    times were measured on a laptop with 8 cores.
