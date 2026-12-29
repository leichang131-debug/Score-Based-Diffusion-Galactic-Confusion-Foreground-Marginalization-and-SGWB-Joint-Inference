# Independent fourth-moment coordinate enclosure

Each control center reads the exact binary64 coefficients of the frozen first replay. Its covariance is the stationary term plus seven Gram bands with registered weights. The current and archived exact-chart inputs are bound by the hashes of the covariance enclosure, equilibration scale, weights, and endpoint arrays. Each archived sheet is verified against its array and receipt fingerprints. The independent calculation uses the same finite-window target.

Let \(C_0\) be the exact scaled covariance, \(F\) the two-limb triangular factor, and \(B\) the two-limb approximate triangular inverse. The two-limb quantities below denote their exact decoded values. Set \(R=C_0-FF^{\mathsf T}\) and \(E=BF-I\). The local covariance enclosure retains the signed first-order terms in

$$
G=BC_0B^{\mathsf T}-I=E+E^{\mathsf T}+EE^{\mathsf T}+BRB^{\mathsf T}.
$$

The split dot product retains the covariance and inverse residuals. Interval errors from the covariance enclosure, low limbs, and dot products are propagated. The triangular matrix \(B\) has positive diagonal, so the factor of \(I+G\) is \(B\operatorname{chol}(C_0)\). For \(X=\operatorname{chol}(I+G)-I\), let \(\Phi\) take the strict lower triangle and half the diagonal. Then

$$
(I+X)^{-1}-I+\Phi(G)=\Phi(XX^{\mathsf T})+X^2(I+X)^{-1}.
$$

The leading entrywise bound is \(\Phi(|G|_{\rm upper})\). The remainder uses \(\eta=\|G\|_F\), \(\|X\|_F\leq\sqrt{1+\eta}\,\eta/(1-\eta)\), and \(\|(I+X)^{-1}\|_2\leq(1-\eta)^{-1/2}\). The implementation bounds the linear map for each source using its absolute coordinate vector. Triangular support excludes rows preceding the first raw input column. The previous global scalar certificate supplies an independent bound, and the code uses the smaller of the two bounds.

The four phase rays \(c,s,c+s,c-s\) have weights \(1/4,1/4,1/16,1/16\). Each ray yields a nonnegative squared-coordinate vector. Arithmetic and whitening radii propagate separately through squaring. Reverse batch and phase order provide an independent accumulation. Nonnegative symmetric rank updates produce lower and upper cell enclosures, with operation-count and subnormal allowances. The archived binary64 cell point uses the positive lower bound of the independent exact cell as scale. All 4,740 diagonal and 11,231,430 strict upper-triangular cells are included. The source-row identity \(\sum_r(\sum_i v_{ri})^2\) independently checks the fourth double trace obtained from the diagonal plus twice the mixed sum. Exact dyadic fixtures check the coordinate brackets. A 90-digit Cholesky fixture checks the covariance and componentwise correction.

The approved numerical reference is the frozen rebuilt source library. The historical archive equivalence decision and its uncertified source error remain separately recorded.
