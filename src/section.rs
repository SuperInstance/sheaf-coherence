use crate::error::SheafError;
use crate::laplacian::SheafLaplacian;
use crate::sheaf::CellularSheaf;

/// A (possibly approximate) global section of a cellular sheaf.
///
/// A global section assigns a vector to each stalk such that
/// restriction maps are satisfied on every edge. Equivalently,
/// it lies in the kernel of the sheaf Laplacian.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GlobalSection {
    /// Stalk values at each node.
    pub values: Vec<Vec<f64>>,
    /// True if `residual <= tol`.
    pub is_exact: bool,
    /// The norm of the edge residuals `F x_i - x_j`.
    pub residual: f64,
}

impl GlobalSection {
    /// Build a section from per-node values and check exactness.
    pub fn new(sheaf: &CellularSheaf, values: Vec<Vec<f64>>, tol: f64) -> Result<Self, SheafError> {
        sheaf.validate()?;
        if values.len() != sheaf.node_count() {
            return Err(SheafError::InvalidNode(values.len()));
        }
        for (i, v) in values.iter().enumerate() {
            if v.len() != sheaf.stalk_dims[i] {
                return Err(SheafError::BeliefDimensionMismatch {
                    agent: format!("node_{i}"),
                    expected: sheaf.stalk_dims[i],
                    got: v.len(),
                });
            }
        }

        let flat = values.iter().flatten().copied().collect::<Vec<_>>();
        let (residual, is_exact) = check(sheaf, &flat, tol)?;

        Ok(Self {
            values,
            is_exact,
            residual,
        })
    }

    /// The unit vector that disagrees least (the smallest eigenvector of the
    /// Laplacian). Only when `is_exact` is true is it a global section.
    pub fn find(sheaf: &CellularSheaf, tol: f64) -> Result<Self, SheafError> {
        let (_, flat) = SheafLaplacian::from_sheaf(sheaf)?
            .smallest_eigenvalue()
            .ok_or(SheafError::InvalidValue)?;
        let (residual, is_exact) = check(sheaf, &flat, tol)?;
        let mut values = Vec::new();
        let mut offset = 0;
        for &d in &sheaf.stalk_dims {
            values.push(flat[offset..offset + d].to_vec());
            offset += d;
        }
        Ok(Self {
            values,
            is_exact,
            residual,
        })
    }

    /// Flatten per-node values into a single vector.
    pub fn flatten(&self) -> Vec<f64> {
        self.values.iter().flatten().copied().collect()
    }
}

fn check(sheaf: &CellularSheaf, x: &[f64], tol: f64) -> Result<(f64, bool), SheafError> {
    if !(tol.is_finite() && tol >= 0.0) {
        return Err(SheafError::InvalidValue);
    }
    let residuals = sheaf.edge_residuals(x)?;
    let residual = residuals
        .iter()
        .flatten()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    Ok((residual, residual <= tol))
}
