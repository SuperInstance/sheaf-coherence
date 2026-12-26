use crate::error::SheafError;
use crate::sheaf::CellularSheaf;

/// The sheaf Laplacian `L = D^T D`, where `D x` stacks `F x_i - x_j` over the
/// edges. `x^T L x` is the sum of squared edge residuals.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SheafLaplacian {
    /// Dense matrix of size `total_dim x total_dim`.
    pub matrix: Vec<Vec<f64>>,
    /// Total dimension (sum of all stalk dimensions).
    pub n: usize,
}

impl SheafLaplacian {
    /// Build the sheaf Laplacian from a cellular sheaf.
    pub fn from_sheaf(sheaf: &CellularSheaf) -> Result<Self, SheafError> {
        sheaf.validate()?;
        let n = sheaf.total_dim();
        let mut matrix = vec![vec![0.0; n]; n];
        let mut offsets = Vec::with_capacity(sheaf.node_count());
        let mut off = 0;
        for &d in &sheaf.stalk_dims {
            offsets.push(off);
            off += d;
        }
        for (i, j, f) in &sheaf.restriction_maps {
            // One row of D per component of the target stalk.
            for (r, row) in f.iter().enumerate() {
                let mut d: Vec<(usize, f64)> = row
                    .iter()
                    .enumerate()
                    .filter(|(_, &v)| v != 0.0)
                    .map(|(c, &v)| (offsets[*i] + c, v))
                    .collect();
                d.push((offsets[*j] + r, -1.0));
                for &(a, va) in &d {
                    for &(b, vb) in &d {
                        matrix[a][b] += va * vb;
                    }
                }
            }
        }
        Ok(Self { matrix, n })
    }

    /// Apply the Laplacian to a flattened vector of length `n`.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.matrix.iter().map(|row| dot(row, x)).collect()
    }

    /// `x^T L x`, the total squared disagreement.
    pub fn quadratic_form(&self, x: &[f64]) -> f64 {
        dot(x, &self.apply(x))
    }

    /// The norm of `L x`.
    pub fn residual_norm(&self, x: &[f64]) -> f64 {
        let lx = self.apply(x);
        dot(&lx, &lx).sqrt()
    }

    /// All eigenpairs, ascending, by Jacobi rotations. Empty for a matrix
    /// that is not finite, square and of size `n`.
    pub fn eigen(&self) -> Vec<(f64, Vec<f64>)> {
        let n = self.n;
        let ok = n <= crate::sheaf::MAX_DIM
            && self.matrix.len() == n
            && self
                .matrix
                .iter()
                .all(|r| r.len() == n && r.iter().all(|v| v.is_finite()));
        if !ok {
            return vec![];
        }
        let mut a = self.matrix.clone();
        let mut v = vec![vec![0.0; n]; n];
        for (i, row) in v.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let total: f64 = a.iter().flatten().map(|x| x * x).sum();
        for _sweep in 0..60 {
            let off: f64 = (0..n)
                .flat_map(|p| (0..n).filter(move |&q| q != p).map(move |q| (p, q)))
                .map(|(p, q)| a[p][q] * a[p][q])
                .sum();
            if off <= total * 1e-28 {
                break;
            }
            for p in 0..n {
                for q in p + 1..n {
                    if a[p][q] == 0.0 {
                        continue;
                    }
                    let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                    let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    for row in a.iter_mut().chain(v.iter_mut()) {
                        let (x, y) = (row[p], row[q]);
                        row[p] = c * x - s * y;
                        row[q] = s * x + c * y;
                    }
                    let (head, tail) = a.split_at_mut(q);
                    for (x, y) in head[p].iter_mut().zip(tail[0].iter_mut()) {
                        let (u, w) = (*x, *y);
                        *x = c * u - s * w;
                        *y = s * u + c * w;
                    }
                }
            }
        }
        let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
            .map(|k| (a[k][k], v.iter().map(|row| row[k]).collect()))
            .collect();
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        pairs
    }

    /// Smallest eigenvalue and a unit eigenvector, `None` if [`Self::eigen`] is empty.
    pub fn smallest_eigenvalue(&self) -> Option<(f64, Vec<f64>)> {
        self.eigen().into_iter().next()
    }

    /// Largest eigenvalue and a unit eigenvector, `None` if [`Self::eigen`] is empty.
    pub fn largest_eigenvalue(&self) -> Option<(f64, Vec<f64>)> {
        self.eigen().pop()
    }

    /// All eigenvalues in ascending order.
    pub fn eigenvalues(&self) -> Vec<f64> {
        self.eigen().into_iter().map(|(value, _)| value).collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
