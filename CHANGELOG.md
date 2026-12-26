# Changelog

## 0.2.0

Breaking:
- An edge agrees when `F x_i = x_j` (it compared `F x_i` with `F x_j`).
- `alignment` is `1 / (1 + weighted RMS disagreement)`; it no longer depends on the origin.
- Agent confidence now weights edges.
- `coherence`, `from_flat`, `from_values`, `find` and the eigenvalue methods take no iteration count.
  `power_iteration` is now `largest_eigenvalue`. Eigenvalues come from Jacobi rotations.
- `get_restriction_map` is directed. An edge to an unknown node is an error, not dropped.
- NaN, empty comparisons and oversized sheaves are errors.
