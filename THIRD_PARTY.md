# Third-party code and algorithms

deblais is dual-licensed under MIT or Apache-2.0, at your option
([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)). All of its
sources were written for deblais and are under these two licenses: it contains
no third-party code, and nothing under the GPL or the LGPL.

## Acknowledgement

deblais grew out of experiments on `network_simplex_simple.h` by Nicolas
Bonneel (<https://github.com/nbonneel/network_simplex>), itself adapted from
the network simplex of the LEMON library (<https://lemon.cs.elte.hu>). None of
that code is part of deblais: its simplex
(`include/deblais/detail/pool_simplex.hpp`) is written from the published
algorithm, the primal network simplex with the strongly feasible trees of
Cunningham (1976), on data structures of its own (pool of arcs, Euler tour in
blocks, dynamic trees). Both works are cited in the
[references](https://keckj.github.io/deblais/references/) of the
documentation.

## Algorithms and snippets

| deblais file | Source | Nature |
| --- | --- | --- |
| `include/deblais/detail/curve.hpp`, function `axesToTranspose` | J. Skilling, "Programming the Hilbert curve", AIP Conference Proceedings 707 (2004) | Implementation of the published algorithm (about fifteen lines) that maps grid coordinates to a Hilbert index. |
| `docs/javascripts/mathjax.js` | MathJax setup documented by Material for MkDocs (MIT) | Configuration of the documentation site, not part of the library. |

## Data and fonts of the documentation

The example [Paris to London](https://keckj.github.io/deblais/paris-london/)
(`docs/demo/paris-london/`, `examples/paris_london.py`) is not part of the
library. Its viewer code is under MIT or Apache-2.0 like the rest of deblais,
but not its data and fonts:

| Files | Source | License |
| --- | --- | --- |
| `docs/demo/paris-london/*.gz`, `paris-london.mp4` | Street networks of OpenStreetMap, © OpenStreetMap contributors (<https://www.openstreetmap.org/copyright>), via OpenFreeMap and OpenMapTiles; the grains and the assignment are derived from them | [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| `docs/demo/paris-london/fonts/InstrumentSerif.ttf` | Instrument Serif, The Instrument Serif Project Authors | SIL Open Font License 1.1, text in `fonts/InstrumentSerif-OFL.txt` |
| `docs/demo/paris-london/fonts/IBMPlexMono.ttf` | IBM Plex Mono, IBM Corp. | SIL Open Font License 1.1, text in `fonts/IBMPlexMono-OFL.txt` |

## Runtime dependencies

The compiled Python module is linked to the GNU OpenMP runtime
(`libgomp.so.1`), which deblais does not redistribute: it uses the copy
shipped by PyTorch or the one of the system.
