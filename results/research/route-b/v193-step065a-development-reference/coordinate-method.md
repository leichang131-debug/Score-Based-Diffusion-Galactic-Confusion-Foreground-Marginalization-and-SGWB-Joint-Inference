# Independent fourth-moment coordinate enclosure

The new numerical reference reads the exact binary64 coefficients of the frozen first replay. Its physical covariance at one control center is the stationary term plus seven Gram bands built from these coefficients, with the same registered band weights, coordinate packing and positive whitening scale. The current and archived exact-chart target inputs are bound by the hashes of the covariance enclosure, scale, weights and endpoint arrays. The archived primary coordinate sheet retains the previous direction and arithmetic lineage. Reloading it checks all array and receipt fingerprints.

Write (C_0) for the exact scaled covariance, (F) for the two-limb refined triangular factor, and (B) for the two-limb approximate triangular inverse. All quantities represent their exact decoded values. The independent local covariance enclosure uses (R=C_0-FF^mathsf T) and (E=BF-I). It keeps the signed first-order terms in

$$
G=BC_0B^mathsf T-I=E+E^mathsf T+EE^mathsf T+BRB^mathsf T.
$$

The split dot product retains the covariance and inverse residuals before multiplication; interval errors from the covariance enclosure, low limbs, and all dot products are propagated. Because (B) is lower triangular with a positive diagonal, the factor of (I+G) is (Boperatorname{chol}(C_0)). For (X=operatorname{chol}(I+G)-I) and triangular projection (Phi) taking the strict lower triangle and half the diagonal,

$$
(I+X)^{-1}-I+Phi(G)=Phi(XX^mathsf T)+X^2(I+X)^{-1}.
$$

The entrywise linear bound is therefore (Phi(|G|_{m upper})). The full residual is bounded using (eta=|G|_F), (|X|_Flesqrt{1+eta}eta/(1-eta)) and (|(I+X)^{-1}|_2le(1-eta)^{-1/2}). Source projections bound the action of the linear map using each source's actual absolute coordinate vector. Triangular support excludes terms preceding the first nonzero raw column. The previous global scalar certificate gives another independently valid upper bound, so the code uses the minimum of these bounds.

Each phase ray (r) gives a positive squared-coordinate vector, using phase weights ({1/4,1/4,1/16,1/16}) for (c,s,c+s,c-s). Reverse batch and phase order provide a separate tile accumulation. For each ray the arithmetic and whitening bounds separately propagate through squaring. Nonnegative symmetric rank updates produce all lower/upper cell enclosures; operation-count and subnormal allowances cover updates. The original same-chart archived binary64 cell point is compared to the independently enclosed exact cell using that cell's positive lower bound as scale. The diagonal and strict upper triangular counts remain 4,740 and 11,231,430. There is no empirical absolute scale floor. The source-row identity (sum_r(sum_i v_{ri})^2) independently checks the diagonal plus twice the mixed sum and its full-source interval. Small exact dyadic cases check the quartic brackets, and a 90-digit Cholesky fixture independently checks the full congruence and component correction.

This procedure assesses reproducible integration and whitening on the frozen reconstructed source library. The original historical equivalence failure and the missing source-error budget remain a separate decision.
