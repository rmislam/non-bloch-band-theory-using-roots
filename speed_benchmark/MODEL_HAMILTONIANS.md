# Hamiltonians for the ten-model literature benchmark

Here are the Hamiltonians used by the ten-model benchmark, written in terms of
\[
  \beta_j=e^{ik_j},\qquad j=x,y,z,
\]
where real \(k_j\) gives the periodic-boundary Bloch Hamiltonian and complex \(k_j\) (equivalently, non-unit-modulus \(\beta_j\)) gives its Laurent-polynomial continuation. A term \(c_{\mathbf n}\boldsymbol\beta^{\mathbf n}\), with \(\boldsymbol\beta^{\mathbf n}=\prod_j\beta_j^{n_j}\), denotes hopping by the displacement encoded by \(\mathbf n\), in the convention used by the model catalog.

For a two-band traceless Hamiltonian written as \(H=\mathbf d\cdot\boldsymbol\sigma\), its characteristic equation is \(\det(EI-H)=E^2-(d_x^2+d_y^2+d_z^2)\). The component functions below are complex Laurent polynomials; no complex conjugation is implied in the square. Scalar entries are the dispersion \(H(\boldsymbol\beta)\) itself.

The equations below reproduce the benchmark catalog and parameter choices, not necessarily every convention or parameter choice in the cited papers. “Published instance” means the catalog identifies the coefficients with a published equation; “benchmark instance” means the catalog chose specific coefficients from a published family.

## Two-dimensional models

### D2-01 — Coupled square-lattice scalar model

\[
H_{2\mathrm D,01}(\beta_x,\beta_y)=
1.2(\beta_x+\beta_y)+0.8(\beta_x^{-1}+\beta_y^{-1})
+\frac12(\beta_x+\beta_x^{-1})(\beta_y+\beta_y^{-1}).
\]

This is the benchmark's \(t=1\), \(t'=0.5\), \(\gamma=0.2\) instance of the square-lattice model family in Ref. [1].

### D2-02 — Non-Hermitian Chern model

\[
H_{2\mathrm D,02}=\begin{pmatrix}
d_z & d_x-i d_y\\
d_x+i d_y & -d_z
\end{pmatrix},
\]
with
\[
\begin{aligned}
d_x&=i\!\left[0.4-\frac12(\beta_x-\beta_x^{-1})\right],\\
d_y&=i\!\left[0.4-\frac12(\beta_y-\beta_y^{-1})\right],\\
d_z&=1.2-\frac12(\beta_x+\beta_x^{-1}+\beta_y+\beta_y^{-1}).
\end{aligned}
\]

The benchmark parameters are \(t=v=1\), \(\gamma=0.4\), and \(m=1.2\), from the non-Hermitian Chern-band model in Ref. [1].

### D2-03 — Nonreciprocal triangular-hopping scalar model

\[
H_{2\mathrm D,03}=2\beta_x+\beta_x^{-1}
+\frac32\beta_y+\beta_y^{-1}
+\frac12\beta_x\beta_y+\beta_x^{-1}\beta_y^{-1}.
\]

The catalog identifies this coefficient set as a published instance of Eq. 76 in Ref. [2].

### D2-04 — Three-hopping dimensional-transmutation model

\[
H_{2\mathrm D,04}=\beta_x^2\beta_y+\beta_x^{-1}\beta_y+\beta_x^{-1}\beta_y^{-1}.
\]

This is the catalog's \(\alpha=2\), range \(\beta=1\), unit-amplitude instance of the three-hopping family discussed in Ref. [3]. Here the symbol \(\beta\) used as a family parameter in the paper is distinct from the complex Bloch variables \(\beta_x,\beta_y\).

### D2-05 — Non-Hermitian Haldane two-band model

\[
H_{2\mathrm D,05}=\begin{pmatrix}
g&f\\
\bar f&-g
\end{pmatrix},
\]
where the symbol \(\bar f\) below is the second Laurent polynomial as defined by the benchmark (it is not complex conjugation away from the unit torus), and
\[
\begin{aligned}
f&=1+\beta_y+\beta_x^{-1}\beta_y,\\
\bar f&=1+\beta_y^{-1}+\beta_x\beta_y^{-1},\\
p&=\beta_x+\beta_y^{-1}+\beta_x^{-1}\beta_y,\\
q&=\beta_x^{-1}+\beta_y+\beta_x\beta_y^{-1},\\
g&=\frac{i}{3\sqrt3}\left(0.1p-0.3q\right).
\end{aligned}
\]

For the source's Cartesian momenta, the primitive Bravais phases here are \(\beta_x=e^{ik_x}\) and \(\beta_y=e^{i(k_x+\sqrt3 k_y)/2}\). Relative to Ref. [4]'s off-diagonal element \(f(\mathbf k)\), this periodic unit-cell gauge multiplies the upper off-diagonal element by \(e^{ik_y/\sqrt3}\) and the lower one by its inverse; it leaves the characteristic polynomial unchanged. The benchmark parameters are \(t=1\), \(\lambda_{\rm left}=0.3\), \(\lambda_{\rm right}=0.1\), and \(U=0\).

## Three-dimensional models

### D3-01 — Clean cubic Hatano–Nelson limit

\[
H_{3\mathrm D,01}=\sum_{j=x,y,z}\left(0.8\beta_j+1.2\beta_j^{-1}\right).
\]

The catalog constructs this polynomial by adding the nearest-neighbor terms independently along all three axes. A local helper module in the benchmark bundle explicitly restates the same polynomial; it does not change the coefficients or the model used in the scan. The parameters are \(t=1\), \(\gamma=0.2\), and clean-limit choice \(s=0\). The catalog associates this model family with Ref. [5]; this coefficient set is the benchmark's stated instance.

### D3-02 — Nonreciprocal cubic model with eight body diagonals

\[
H_{3\mathrm D,02}=\sum_{j=x,y,z}\left(0.8\beta_j+1.2\beta_j^{-1}\right)
+\frac12(\beta_x+\beta_x^{-1})(\beta_y+\beta_y^{-1})(\beta_z+\beta_z^{-1}).
\]

Equivalently, the last term is \(\frac12\sum_{s_x,s_y,s_z=\pm1}\beta_x^{s_x}\beta_y^{s_y}\beta_z^{s_z}\), i.e. eight body-diagonal hoppings. The catalog identifies this as the \(t=1\), \(\gamma=0.2\), \(s=0.5\) instance of the family in Ref. [5].

### D3-03 — Reciprocal non-Hermitian cubic model with one body-diagonal pair

\[
H_{3\mathrm D,03}=\frac12(\beta_x+\beta_x^{-1})
+\frac12(\beta_y+\beta_y^{-1})
+(\beta_z+\beta_z^{-1})
+\frac{i}{2}(\beta_x\beta_y\beta_z+\beta_x^{-1}\beta_y^{-1}\beta_z^{-1}).
\]

This is the catalog's \((t_x,t_y,t_z,t_{xyz})=(0.5,0.5,1,0.5i)\) instance, identified with Eq. 48 of Ref. [2].

### D3-04 — Anisotropic complex-coupling cubic instance

\[
H_{3\mathrm D,04}=0.6(\beta_x+\beta_x^{-1})
+(\beta_y+\beta_y^{-1})
+0.8(\beta_z+\beta_z^{-1})
+(0.25+0.35i)(\beta_x\beta_y\beta_z+\beta_x^{-1}\beta_y^{-1}\beta_z^{-1}).
\]

This is the catalog's \((t_x,t_y,t_z,t_{xyz})=(0.6,1,0.8,0.25+0.35i)\) parameter choice from the family in Ref. [2].

### D3-05 — Exactly solvable 3D cubic model

The replacement model is the four-band cubic Hamiltonian in Ref. [6]. Its two dispersive eigenvalues obey
\[
E^2=C+\sum_{j=x,y,z}\left(a_j\beta_j+b_j\beta_j^{-1}\right),
\qquad a_j=t_j+\sqrt3,\quad b_j=t_j-\sqrt3,
\]
with \((t_x,t_y,t_z)=(1.8,1.8,1.5)\) and \(C=\sum_j(a_jb_j+1)\). The other two bands are flat at zero. These parameters use the NH cubic-model path in Fig. 8 at \(t_1=1.8\); the corresponding finite-size spectrum is shown in Fig. 10(d). RootGap and Ronkin use the reduced six-term Laurent polynomial and the transformed energy \(E_{\rm solver}=E^2-C\); each conditional polynomial is quadratic. The analytic OBC spectrum provides an independent reference for selecting the benchmark grid.

## References

1. H.-Y. Wang, F. Song, and Z. Wang, “Amoeba Formulation of Non-Bloch Band Theory in Arbitrary Dimensions,” *Phys. Rev. X* **14**, 021011 (2024), [arXiv:2212.11743](https://arxiv.org/abs/2212.11743). The catalog points to the square-lattice scalar model and the non-Hermitian Chern-band model in this work.
2. K. Zhang, C. Shu, and K. Sun, “Algebraic non-Hermitian skin effect and unified non-Bloch band theory in arbitrary dimensions,” [arXiv:2406.06682v2](https://arxiv.org/abs/2406.06682v2) (2025); published as “Algebraic Non-Hermitian Skin Effect and Generalized Fermi Surface Formula in Arbitrary Dimensions,” *Phys. Rev. X* **15**, 031039 (2025), [doi:10.1103/cwwd-bclc](https://doi.org/10.1103/cwwd-bclc). The benchmark catalog attributes D2-03 to Eq. 76 and the cubic family for D3-03/04 to Eq. 48 of the arXiv version.
3. H. Jiang and C. H. Lee, “Dimensional Transmutation from Non-Hermiticity,” *Phys. Rev. Lett.* **131**, 076401 (2023), [doi:10.1103/PhysRevLett.131.076401](https://doi.org/10.1103/PhysRevLett.131.076401). D2-04 is the catalog's specific three-hopping instance of the published family.
4. M. Ezawa, “Electric circuits for non-Hermitian Chern insulators,” *Phys. Rev. B* **100**, 081401 (2019), [arXiv:1904.03823](https://arxiv.org/abs/1904.03823). The paper studies a non-Hermitian Haldane model with non-Hermitian spin-orbit coupling; the benchmark uses the catalog's stated periodic-gauge parameters.
5. F. Song, H.-Y. Wang, and Z. Wang, “Non-Bloch PT symmetry breaking: Universal threshold and dimensional surprise,” *A Festschrift in Honor of the C. N. Yang Centenary*, pp. 299–311 (2022), [arXiv:2102.02230](https://arxiv.org/abs/2102.02230). The benchmark catalog associates its cubic Hatano–Nelson family with this work; D3-01 above is the catalog's clean-limit instance.
6. F. Yang and E. J. Bergholtz, “Anatomy of higher-order non-Hermitian skin and boundary modes,” *Phys. Rev. Research* **7**, 023233 (2025), [doi:10.1103/PhysRevResearch.7.023233](https://doi.org/10.1103/PhysRevResearch.7.023233). D3-05 uses the published Fig. 10(d) parameters and the exact dispersive factor described by Eqs. 2.4 and 2.27.

## Reproducibility source

The benchmark coefficient dictionaries and provenance fields are in [`literature_models/models_2d.py`](literature_models/models_2d.py) and [`literature_models/models_3d.py`](literature_models/models_3d.py).
