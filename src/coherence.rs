use crate::error::SheafError;
use crate::laplacian::SheafLaplacian;
use crate::sheaf::CellularSheaf;

/// How well a belief assignment agrees across the sheaf.
///
/// `alignment = 1 / (1 + d)`, where `d` is the weighted root mean square of
/// `||F x_i - x_j||` over the edges. 1 means every edge agrees. It depends on
/// the units of the beliefs; with identity maps it does not depend on the origin.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CoherenceMeasure {
    /// Overall alignment score in [0, 1].
    pub alignment: f64,
    /// `||F x_i - x_j||` per edge, unweighted.
    pub disagreement: Vec<f64>,
    /// Unit eigenvector of the smallest nonzero eigenvalue of the Laplacian;
    /// empty if there is none.
    pub dominant_mode: Vec<f64>,
}

impl CoherenceMeasure {
    /// Coherence of a flat belief vector, every edge weighted equally.
    pub fn from_flat(sheaf: &CellularSheaf, x: &[f64]) -> Result<Self, SheafError> {
        let weights = vec![1.0; sheaf.restriction_maps.len()];
        Self::weighted(sheaf, x, &weights)
    }

    /// Coherence with one non-negative weight per edge. An error if no weight
    /// is positive: agreement is then not known.
    pub fn weighted(sheaf: &CellularSheaf, x: &[f64], weights: &[f64]) -> Result<Self, SheafError> {
        let residuals = sheaf.edge_residuals(x)?;
        if weights.len() != residuals.len() || !weights.iter().all(|w| w.is_finite() && *w >= 0.0) {
            return Err(SheafError::InvalidValue);
        }
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return Err(SheafError::NothingToCompare);
        }
        let disagreement: Vec<f64> = residuals
            .iter()
            .map(|r| r.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        let mean: f64 = disagreement
            .iter()
            .zip(weights)
            .map(|(d, w)| w / total * d * d)
            .sum();
        let pairs = SheafLaplacian::from_sheaf(sheaf)?.eigen();
        let cut = pairs.last().map_or(0.0, |p| p.0.abs()) * 1e-9;
        let dominant_mode = pairs
            .into_iter()
            .find(|p| p.0 > cut)
            .map_or_else(Vec::new, |p| p.1);
        let alignment = 1.0 / (1.0 + mean.sqrt());
        if !alignment.is_finite() {
            return Err(SheafError::InvalidValue);
        }
        Ok(Self {
            alignment,
            disagreement,
            dominant_mode,
        })
    }

    /// Coherence from per-node values.
    pub fn from_values(sheaf: &CellularSheaf, values: &[Vec<f64>]) -> Result<Self, SheafError> {
        if values.len() != sheaf.node_count()
            || values
                .iter()
                .zip(&sheaf.stalk_dims)
                .any(|(v, &d)| v.len() != d)
        {
            return Err(SheafError::InvalidNode(values.len()));
        }
        let flat: Vec<f64> = values.iter().flatten().copied().collect();
        Self::from_flat(sheaf, &flat)
    }

    /// True if alignment is above a threshold.
    pub fn is_aligned(&self, threshold: f64) -> bool {
        self.alignment >= threshold
    }

    /// Average per-edge disagreement.
    pub fn avg_disagreement(&self) -> f64 {
        if self.disagreement.is_empty() {
            return 0.0;
        }
        self.disagreement.iter().sum::<f64>() / self.disagreement.len() as f64
    }

    /// Maximum per-edge disagreement.
    pub fn max_disagreement(&self) -> f64 {
        self.disagreement.iter().cloned().fold(0.0_f64, f64::max)
    }
}
