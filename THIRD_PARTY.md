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

## Runtime dependencies

The compiled Python module is linked to the GNU OpenMP runtime
(`libgomp.so.1`), which deblais does not redistribute: it uses the copy
shipped by PyTorch or the one of the system.
