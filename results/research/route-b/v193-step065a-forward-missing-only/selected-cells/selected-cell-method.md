# Selected-cell whitening comparison

The test uses the two already sealed Triangle hybrid coefficient banks and their registered binary64 covariance assemblies. For each development-A center the script evaluates the previous spatial replay's maximum-discrepancy diagonal and mixed entries. A second command may include the maximum-discrepancy entries from the new independent full replay. That second selection attributes the largest observed discrepancies after the fact. It adds no acceptance criterion.

Let $Q(S,C,\mathrm{alg})$ denote a physical fourth-order cell. The source bank is $S$, the covariance assembly is $C$, and $\mathrm{alg}$ is the Cholesky algorithm. Each of the four evaluations uses the same adjoint triangular API and exact ordered source roster, with all seven bands and four registered phase rays. The four intermediate values separate the differences between emitter factors, the choice of the assembled covariance chart, and the choice of factorization algorithm.

$$
\begin{aligned}
Q_0 &= Q(A,C_A,\mathrm{dense}),\\
Q_1 &= Q(B,C_A,\mathrm{dense}),\\
Q_2 &= Q(B,C_B,\mathrm{dense}),\\
Q_3 &= Q(B,C_B,\mathrm{blocked}).
\end{aligned}
$$

The signed contributions are $Q_0-Q_1$, $Q_1-Q_2$ and $Q_2-Q_3$, each divided by the positive blocked-chart endpoint $Q_3$. These are point discrepancies evaluated in binary64 under one order of attribution. They supplement the original coordinate-sheet comparison, which uses forward triangular solves over the whole matrix and compares all coordinates. The selected cells can identify sensitivity to a changed chart or factorization algorithm. They carry no forward-error certificate for the original archived source bank, and do not replace the complete four-control test.

## Results on the earlier worst cells

| Center | Packed cells | Total | Source | Covariance whitening | Factor algorithm |
| --- | --- | ---: | ---: | ---: | ---: |
| a-010 | 4483 / 4483 | 6.1507e-10 | 2.3897e-18 | 2.4881e-10 | 3.6626e-10 |
| a-010 | 1524 / 2292 | -2.8698e-07 | 2.8934e-15 | -6.4064e-08 | -2.2291e-07 |
| a-012 | 2117 / 2117 | 3.3451e-10 | -2.5694e-19 | -1.6272e-11 | 3.5078e-10 |
| a-012 | 3125 / 4559 | -3.8337e-08 | 8.2158e-13 | -2.2071e-08 | -1.6268e-08 |
| a-013 | 2114 / 2114 | -1.6000e-10 | 1.9549e-19 | 3.6576e-11 | -1.9658e-10 |
| a-013 | 1001 / 2360 | 3.3694e-08 | -4.4666e-14 | -1.3058e-08 | 4.6752e-08 |
| a-040 | 2113 / 2113 | 9.9544e-10 | 1.3970e-19 | 3.0796e-10 | 6.8748e-10 |
| a-040 | 1524 / 2281 | 2.2213e-07 | 1.2505e-15 | 7.4773e-08 | 1.4736e-07 |

The source-only effect under the exact same factor is below 8.22e-13 on these eight cells. The covariance-chart change and factor algorithm terms account for the observed end-to-end differences. Matching the whitening algorithm alone therefore removes only part of the discrepancy. Holding the covariance chart fixed is also necessary to isolate the source term.
