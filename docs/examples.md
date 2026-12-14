# Examples

The examples come in three families. In balanced transport, all of the mass
moves. In partial transport, a prescribed amount moves and the solver chooses
which part. In unbalanced transport, the mass created or destroyed pays a
penalty and the solver chooses how much moves.

Six problems also run in the browser as interactive demos:
[Paris to London](paris-london.md),
[from the Earth to a galaxy](earth-galaxy.md),
[a light show](drone-show.md),
[particles in two vortices](two-vortices.md),
[a site in relief](earthworks-3d.md), the cuts and fills of Monge in 3D,
and [leaving the concert](concert-exit.md), a crowd of 14,000 and seats for
six people in seven.

## Balanced transport

All of the mass moves: assignments between points, and transport between
weighted clouds.

<div class="grid cards three" markdown>

-   [![Three steps of the morphing of deblais into remblais](examples/thumbnails/morph.jpg){ .no-zoom }](morphing.md)

    **[Morphing two words](morphing.md)**

    100,000 grains of sand travel in straight lines from one word to the
    other: the displacement interpolation of McCann.

-   [![A rocket launch recolored with the colors of a cup of coffee](examples/thumbnails/color-transfer.jpg){ .no-zoom }](color-transfer.md)

    **[Color transfer](color-transfer.md)**

    A photograph takes the colors of another, for the least total squared
    displacement of the colors.

-   [![Stippling of the cameraman picture](examples/thumbnails/stippling.jpg){ .no-zoom }](stippling.md)

    **[Stippling](stippling.md)**

    20,000 dots of ink draw a picture, each dot carrying the same amount of
    ink.

</div>

A fourth script trains [a generative network](generative.md) with the exact
squared Wasserstein-2 distance as its loss.

## Partial transport

Part of the data has no counterpart, and the amount that moves is known or
estimated: the part of a shape that a scan shows, the bikes a crew can move
in one night. The page on
[partial transport](partial-transport.md) gives the problem and its options.

<div class="grid cards three" markdown>

-   [![A letter R placed on a rotated scan of a part of it, among clutter](examples/thumbnails/registration.jpg){ .no-zoom }](registration.md)

    **[Registration with clutter](registration.md)**

    A shape is aligned with a scan that holds only a part of it, among
    points that belong to nothing.

-   [![Bikes moved overnight from the full stations of a city centre to the empty ones of its outskirts](examples/thumbnails/bike-rebalancing.jpg){ .no-zoom }](bike-rebalancing.md)

    **[Rebalancing bike stations](bike-rebalancing.md)**

    A crew moves 500 bikes overnight: which stations to serve, and the
    marginal cost of one more bike.

-   [![The parts of an ellipse and a crescent that a partial transport moves, for growing amounts](examples/thumbnails/free-boundaries.jpg){ .no-zoom }](free-boundaries.md)

    **[Free boundaries](free-boundaries.md)**

    Which part of each shape moves, as the amount grows: the active regions
    of Caffarelli and McCann.

</div>

## Unbalanced transport

Choose the price of changing each marginal. The examples below use
`TV`, `KL`, `L2` and functions given to `Divergence`. The
[unbalanced guide](unbalanced-transport.md#penalties-at-a-glance)
also shows how to give a divergence by its law and how to combine
two penalties.

| Penalty | What it models | Object |
| --- | --- | --- |
| [Total variation](#total-variation) | a price per unit: a unit moves or stays | `deblais.TV(weight)` |
| [Kullback-Leibler](#kullback-leibler) | a growth: each mass is multiplied by a factor | `deblais.KL(weight)` |
| [Quadratic](#quadratic) | a supply or a demand curve: each mass moves with its price | `deblais.L2(weight)` |
| [KL mixture](unbalanced-transport.md#a-divergence-given-by-its-law) | shares with different responses to price, with an optional shift | `deblais.KLMixture(weight, shares, rates, shift)` |
| [By its law](unbalanced-transport.md#a-divergence-given-by-its-law) | the mass a point holds at each price | `deblais.ExpSumDivergence(law, weight, offset=offset)` |
| [Fixed side](unbalanced-transport.md#one-penalty-per-side) | a marginal that keeps its masses | `deblais.Fixed()` |
| [Of your own](#a-penalty-of-your-own) | any convex divergence whose slope does not decrease and becomes positive, as an expression or a C++ string | `deblais.Divergence(function, weight)` |

### Total variation

Each unit left behind pays the same price: earth not worth its haul,
particles that appear or vanish. This is `deblais.TV(weight)`.

<div class="grid cards three" markdown>

-   [![A site with its cuts and fills, and the haul of least price](examples/thumbnails/earthworks.jpg){ .no-zoom }](cut-and-fill.md)

    **[Cut and fill](cut-and-fill.md)**

    How much earth to move on a building site, and how far: Monge's
    problem, with a spoil heap and a borrow pit.

-   [![The tracks of particles in two vortices, with the last unlinked detections](examples/thumbnails/particle-tracking.jpg){ .no-zoom }](particle-tracking.md)

    **[Tracking particles that appear and vanish](particle-tracking.md)**

    The detections of two frames are linked at a price per link, and
    detections without a counterpart stay unlinked.

-   [![Drivers sent to the ride requests of a city at rush hour](examples/thumbnails/ride-dispatch.jpg){ .no-zoom }](ride-dispatch.md)

    **[Dispatching rides](ride-dispatch.md)**

    Which requests to serve and with which drivers, when a long pickup
    costs more than the ride earns.

</div>

### Kullback-Leibler

Each mass is multiplied by a factor and never vanishes, like a population
that grows or shrinks. This is `deblais.KL(weight)`.

<div class="grid cards three" markdown>

-   [![The growth of each cell of a population, read on the plan between two snapshots](examples/thumbnails/growth.jpg){ .no-zoom }](population-growth.md)

    **[Growth of a population](population-growth.md)**

    The mean number of descendants of each cell between two snapshots,
    under a growth model, from the two clouds alone.

</div>

### Quadratic

Each mass changes in proportion to its price and can reach zero, like a
supply or demand curve. This is `deblais.L2(weight)`.

<div class="grid cards three" markdown>

-   [![The price of a grain at each farm and in each town of a country](examples/thumbnails/markets.jpg){ .no-zoom }](grain-markets.md)

    **[Prices between farms and towns](grain-markets.md)**

    The prices at which every market clears when grain pays its freight,
    and the farms too far from any town to grow anything.

</div>

### A penalty of your own

Any convex divergence whose slope does not decrease and becomes positive,
passed in a [`deblais.Divergence`](unbalanced-transport.md#a-penalty-of-your-own):
an expression, which symox differentiates, or a C++ string or a Python
function, given with its derivative as `grad=`.

<div class="grid cards three" markdown>

-   [![The fraction of its mass that each point of two shapes keeps under six of the eight divergences](examples/thumbnails/penalty-zoo.jpg){ .no-zoom }](penalty-zoo.md)

    **[A zoo of penalties](penalty-zoo.md)**

    Eight divergences on the same two shapes, from total variation to
    Burg: the tail of each law decides which points are let go and how
    much the others keep.

-   [![The cells of a population that a Kullback-Leibler penalty reads as dividing more than once](examples/thumbnails/growth-ceiling.jpg){ .no-zoom }](growth-ceiling.md)

    **[Growth with a ceiling](growth-ceiling.md)**

    Cells that divide at most once, and a penalty with an infinite slope
    at two descendants: no cell is credited with more than it can do.

-   [![A rocket at night recolored with the shadows of a cup of coffee, each used at most three times its share](examples/thumbnails/palette-range.jpg){ .no-zoom }](palette-range.md)

    **[A palette within a range](palette-range.md)**

    Color transfer between images with different color proportions: a
    penalty on one side only, with a wall, whose limit is a partial
    transport.

-   [![A city whose inhabitants are colored by the counter that the optimum sends them to](examples/thumbnails/queue-anarchy.jpg){ .no-zoom }](queue-anarchy.md)

    **[Queues and the price of anarchy](queue-anarchy.md)**

    A city and its counters, where the penalty is a queue, least at an
    empty counter: the optimum, the equilibrium, and what selfishness
    costs.

-   [![A country whose shops are colored by the chance that they run out of stock after a warehouse lost half of its own](examples/thumbnails/newsvendor-map.jpg){ .no-zoom }](newsvendor-map.md)

    **[Stocks under random demand](newsvendor-map.md)**

    Five warehouses and a newsvendor in every shop, where the penalty is
    an expected cost that grows linearly: what a unit is worth at each
    warehouse when one of them loses its stock.

</div>

!!! note "Running the scripts"

    The scripts are in the
    [`examples/`](https://github.com/keckj/deblais/tree/main/examples) folder of
    the repository. Each one solves exact transports between discrete
    measures, weighted point clouds or grids, and draws a figure. They need
    NumPy, Matplotlib and Pillow. The sample pictures come from
    scikit-image, the generative network needs PyTorch, and some scripts
    need SciPy. The symbolic penalties in these scripts need Symox,
    Linux and a C++17 compiler. The times were measured on a laptop with 8 cores.
