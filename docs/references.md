# References

For an annotated reading guide, see the [bibliography by problem](bibliography.md).

- **The problem.** G. Monge. *Mémoire sur la théorie des déblais et des
  remblais.* Histoire de l'Académie Royale des Sciences de Paris, 1781.
  [Record of the work](https://www.huntington.org/collections/lib-750474)
- **Network simplex for transport between point clouds.** N. Bonneel,
  M. van de Panne, S. Paris, W. Heidrich. *Displacement Interpolation Using
  Lagrangian Mass Transport.* ACM Transactions on Graphics (SIGGRAPH Asia)
  30(6), 2011. [doi:10.1145/2070781.2024192](https://doi.org/10.1145/2070781.2024192).
  The implementation that accompanies this paper,
  <https://github.com/nbonneel/network_simplex>, was the starting point and
  the baseline of the experiments that led to deblais.
- **LEMON**, the graph library whose network simplex this implementation
  adapts. B. Dezső, A. Jüttner, P. Kovács. *LEMON - an Open Source C++ Graph
  Template Library.* Electronic Notes in Theoretical Computer Science 264(5),
  pp. 23-45, 2011. [doi:10.1016/j.entcs.2011.06.003](https://doi.org/10.1016/j.entcs.2011.06.003),
  <https://lemon.cs.elte.hu>
- **Strongly feasible trees.** W. H. Cunningham. *A network simplex method.*
  Mathematical Programming 11, pp. 105-116, 1976.
  [doi:10.1007/BF01580379](https://doi.org/10.1007/BF01580379)
- **Dynamic trees**, used for the tree updates of the simplex. D. D. Sleator,
  R. E. Tarjan. *A data structure for dynamic trees.* Journal of Computer and
  System Sciences 26(3), pp. 362-391, 1983.
  [doi:10.1016/0022-0000(83)90006-5](https://doi.org/10.1016/0022-0000(83)90006-5)
- **Auction algorithm**, used on assignment problems. D. P. Bertsekas. *The
  auction algorithm: A distributed relaxation method for the assignment
  problem.* Annals of Operations Research 14, pp. 105-123, 1988.
  [doi:10.1007/BF02186476](https://doi.org/10.1007/BF02186476)
- **Multiscale solvers for dense transport.** B. Schmitzer. *A Sparse
  Multiscale Algorithm for Dense Optimal Transport.* Journal of Mathematical
  Imaging and Vision 56, pp. 238-259, 2016.
  [doi:10.1007/s10851-016-0653-9](https://doi.org/10.1007/s10851-016-0653-9)
- **Domain decomposition for optimal transport.** J.-D. Benamou. *A domain
  decomposition method for the polar factorization of vector-valued
  mappings.* SIAM Journal on Numerical Analysis 32(6), pp. 1808-1838, 1995.
  [doi:10.1137/0732082](https://doi.org/10.1137/0732082).
  M. Bonafini, B. Schmitzer. *Domain decomposition for entropy regularized
  optimal transport.* Numerische Mathematik 149, pp. 819-870, 2021.
  [doi:10.1007/s00211-021-01245-0](https://doi.org/10.1007/s00211-021-01245-0)
- **Hilbert curve in any dimension.** J. Skilling. *Programming the Hilbert
  curve.* AIP Conference Proceedings 707, pp. 381-387, 2004.
  [doi:10.1063/1.1751381](https://doi.org/10.1063/1.1751381)
- **DOTmark**, the benchmark of the [DOTmark](dotmark.md) page. J. Schrieber,
  D. Schuhmacher, C. Gottschlich. *DOTmark - A Benchmark for Discrete Optimal
  Transport.* IEEE Access 5, pp. 271-282, 2017.
  [doi:10.1109/ACCESS.2016.2639065](https://doi.org/10.1109/ACCESS.2016.2639065)
- **Partial transport**, the subject of the [Partial transport](partial-transport.md)
  page. L. A. Caffarelli, R. J. McCann. *Free boundaries in optimal transport
  and Monge-Ampère obstacle problems.* Annals of Mathematics 171(2),
  pp. 673-730, 2010.
  [doi:10.4007/annals.2010.171.673](https://doi.org/10.4007/annals.2010.171.673).
  A. Figalli. *The optimal partial transport problem.* Archive for Rational
  Mechanics and Analysis 195(2), pp. 533-560, 2010.
  [doi:10.1007/s00205-008-0212-7](https://doi.org/10.1007/s00205-008-0212-7)
- **Unbalanced transport**, the subject of the
  [Unbalanced transport](unbalanced-transport.md) page, where each penalty
  has its own references. M. Liero, A. Mielke, G. Savaré. *Optimal
  entropy-transport problems and a new Hellinger-Kantorovich distance
  between positive measures.* Inventiones mathematicae 211(3),
  pp. 969-1117, 2018.
  [doi:10.1007/s00222-017-0759-8](https://doi.org/10.1007/s00222-017-0759-8).
  L. Chapel, R. Flamary, H. Wu, C. Févotte, G. Gasso. *Unbalanced optimal
  transport through non-negative penalized linear regression.* NeurIPS 2021.
  [arXiv:2106.04145](https://arxiv.org/abs/2106.04145)
- **Forest simplex**, the method deblais uses for KL, quadratic penalties
  and [divergences given by their law](unbalanced-transport.md#a-divergence-given-by-its-law)
  or through tangent quadratic problems. G. Agazzotti,
  A. Chambolle, C. W. Royer. *A Network Simplex Framework for Discrete
  Unbalanced Optimal Transport.* 2026.
  [arXiv:2610.13847](https://arxiv.org/abs/2610.13847).
  deblais follows the model and the pivots of this paper, with its own
  tree updates, starting plans and search for violated pairs.
- **POT**, the library that the tests and the measurements compare against.
  R. Flamary et al. *POT: Python Optimal Transport.* Journal of Machine
  Learning Research 22(78), pp. 1-8, 2021.
  [jmlr.org/papers/v22/20-451](https://jmlr.org/papers/v22/20-451.html),
  <https://pythonot.github.io>
- **Entropic transport**, the subject of the twin project
  [remblais](https://github.com/keckj/remblais): see its
  [references](https://keckj.github.io/remblais/references/).
- **A general reference.** G. Peyré, M. Cuturi. *Computational Optimal
  Transport.* Foundations and Trends in Machine Learning 11(5-6), 2019.
  [arXiv:1803.00567](https://arxiv.org/abs/1803.00567)
