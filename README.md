# Hypercyclicity and Mixing of Exponentially Biased Backward Shifts on the Quadrant

Yitzchak Shmalo, Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem.

Paper: [main.pdf](main.pdf) (source: [main.tex](main.tex)). Zenodo: [10.5281/zenodo.25485627](https://doi.org/10.5281/zenodo.25485627)

## Abstract

Let λ, μ > 0 and let (a_m) be a positive sequence with sup_m a_m/a_{m+1} < ∞. On the weighted Hilbert space X of complex arrays on the infinite quadrant N_0^2 with norm ‖x‖ = (Σ_{i,j≥0} (λ^i μ^j a_{i+j} |x_{i,j}|)^2)^{1/2}, consider the backward shift (Bx)_{i,j} = x_{i+1,j} + x_{i,j+1}. Setting ρ = 1/λ + 1/μ, we prove that B is hypercyclic if and only if B is weakly mixing, and both hold if and only if liminf_{m→∞} (m+1)^s a_m/ρ^m = 0 for every real s ≥ 0; moreover, B is topologically mixing if and only if lim_{m→∞} (m+1)^s a_m/ρ^m = 0 for every s ≥ 0. This gives an explicit non-radial scalar criterion answering a family of cases of the infinite-quadrant question of Baranov, Lishanskii and Papathanasiou and of Chen, Wang and Zhou, and complements the recent abstract matrix-norm characterization of Wang and Li by evaluating the exact smallest-singular-value asymptotics of the biased Pascal transfer matrices. In particular, the normalized smallest singular values satisfy a uniform Loewner domination by the balanced radial transfer. We also construct an explicit bounded Hilbert-space weight sequence in this family for which B is weakly mixing yet not mixing.

## Files

- `main.tex`, `main.pdf`: the paper (build with pdflatex; `glyphtounicode.tex` is included for the text layer).
- `code/verify_shift.py`: exact rational checks of the singular-value comparisons in the paper; `python code/verify_shift.py` prints the contents of `code/verify_shift.log`.
