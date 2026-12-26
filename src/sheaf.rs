use crate::error::SheafError;

/// Largest supported total dimension (the matrices here are dense).
pub const MAX_DIM: usize = 512;
/// Largest supported number of edges.
pub const MAX_EDGES: usize = MAX_DIM * MAX_DIM;

fn check_size(n: usize, stalk_dim: usize) -> Result<(), SheafError> {
    if n == 0 || stalk_dim == 0 {
        return Err(SheafError::EmptySheaf);
    }
    match n.checked_mul(stalk_dim) {
        Some(d) if d <= MAX_DIM => Ok(()),
        _ => Err(SheafError::TooLarge),
    }
}

/// A cellular sheaf over a graph.
///
/// Assigns a vector space (stalk) of dimension `stalk_dims[i]` to each node `i`,
/// and a matrix `F` to each directed edge `(i, j)`. The edge agrees when
/// `F x_i = x_j`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CellularSheaf {
    /// Adjacency list: `graph[i]` contains neighbors of node `i`.
    pub graph: Vec<Vec<usize>>,
    /// Dimension of the stalk (vector space) at each node.
    pub stalk_dims: Vec<usize>,
    /// Restriction maps as `(source, target, matrix)` triples.
    /// The matrix maps from stalk[source] to stalk[target].
    pub restriction_maps: Vec<(usize, usize, Vec<Vec<f64>>)>,
}

impl CellularSheaf {
    /// Build a constant sheaf: every stalk has the same dimension,
    /// and every restriction map is the identity matrix.
    pub fn constant(n: usize, stalk_dim: usize) -> Result<Self, SheafError> {
        check_size(n, stalk_dim)?;
        let graph = vec![vec![]; n];
        let stalk_dims = vec![stalk_dim; n];
        Ok(Self {
            graph,
            stalk_dims,
            restriction_maps: vec![],
        })
    }

    /// Build a sheaf on a path graph `0 — 1 — 2 — … — (n-1)` with constant stalk dimension.
    pub fn path(n: usize, stalk_dim: usize) -> Result<Self, SheafError> {
        check_size(n, stalk_dim)?;
        let mut graph = vec![vec![]; n];
        let mut restriction_maps = Vec::new();
        let identity = identity_matrix(stalk_dim);
        for i in 0..n.saturating_sub(1) {
            graph[i].push(i + 1);
            graph[i + 1].push(i);
            restriction_maps.push((i, i + 1, identity.clone()));
        }
        Ok(Self {
            graph,
            stalk_dims: vec![stalk_dim; n],
            restriction_maps,
        })
    }

    /// Build a sheaf on a cycle graph with constant stalk dimension.
    pub fn cycle(n: usize, stalk_dim: usize) -> Result<Self, SheafError> {
        if n < 3 {
            return Err(SheafError::EmptySheaf);
        }
        let mut sheaf = Self::path(n, stalk_dim)?;
        // close the cycle: edge (n-1, 0)
        let identity = identity_matrix(stalk_dim);
        sheaf.graph[n - 1].push(0);
        sheaf.graph[0].push(n - 1);
        sheaf.restriction_maps.push((n - 1, 0, identity));
        Ok(sheaf)
    }

    /// Build a sheaf on a complete graph with constant stalk dimension.
    pub fn complete(n: usize, stalk_dim: usize) -> Result<Self, SheafError> {
        check_size(n, stalk_dim)?;
        let mut graph = vec![vec![]; n];
        let mut restriction_maps = Vec::new();
        let identity = identity_matrix(stalk_dim);
        for i in 0..n {
            for j in (i + 1)..n {
                graph[i].push(j);
                graph[j].push(i);
                restriction_maps.push((i, j, identity.clone()));
            }
        }
        Ok(Self {
            graph,
            stalk_dims: vec![stalk_dim; n],
            restriction_maps,
        })
    }

    /// Build a sheaf with a custom adjacency list, stalk dims, and restriction maps.
    pub fn builder() -> SheafBuilder {
        SheafBuilder::default()
    }

    /// Number of nodes.
    pub fn node_count(&self) -> usize {
        self.stalk_dims.len()
    }

    /// Total dimension of the global section space (sum of stalk dims).
    pub fn total_dim(&self) -> usize {
        self.stalk_dims.iter().fold(0, |a, &d| a.saturating_add(d))
    }

    /// Validate internal consistency.
    pub fn validate(&self) -> Result<(), SheafError> {
        if self.stalk_dims.is_empty() || self.stalk_dims.contains(&0) {
            return Err(SheafError::EmptySheaf);
        }
        if self.total_dim() > MAX_DIM || self.restriction_maps.len() > MAX_EDGES {
            return Err(SheafError::TooLarge);
        }
        let n = self.stalk_dims.len();
        for (i, j, mat) in &self.restriction_maps {
            if *i >= n || *j >= n {
                return Err(SheafError::InvalidEdge(*i, *j));
            }
            let expected_rows = self.stalk_dims[*j];
            let expected_cols = self.stalk_dims[*i];
            let bad_row = mat.iter().find(|r| r.len() != expected_cols);
            if mat.len() != expected_rows || bad_row.is_some() {
                return Err(SheafError::DimensionMismatch {
                    edge: (*i, *j),
                    expected_rows,
                    expected_cols,
                    got_rows: mat.len(),
                    got_cols: bad_row.map_or(expected_cols, Vec::len),
                });
            }
            if !mat.iter().flatten().all(|v| v.is_finite()) {
                return Err(SheafError::InvalidValue);
            }
        }
        Ok(())
    }

    /// `F x_i - x_j` for every edge, in order.
    pub fn edge_residuals(&self, x: &[f64]) -> Result<Vec<Vec<f64>>, SheafError> {
        self.validate()?;
        if x.len() != self.total_dim() {
            return Err(SheafError::BeliefDimensionMismatch {
                agent: "global".into(),
                expected: self.total_dim(),
                got: x.len(),
            });
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SheafError::InvalidValue);
        }
        let mut offsets = vec![0];
        for &d in &self.stalk_dims {
            offsets.push(offsets[offsets.len() - 1] + d);
        }
        Ok(self
            .restriction_maps
            .iter()
            .map(|(i, j, f)| {
                let x_i = &x[offsets[*i]..offsets[*i + 1]];
                let x_j = &x[offsets[*j]..offsets[*j + 1]];
                f.iter()
                    .zip(x_j)
                    .map(|(row, b)| row.iter().zip(x_i).map(|(a, v)| a * v).sum::<f64>() - b)
                    .collect()
            })
            .collect())
    }

    /// Get restriction map from node `i` to node `j`, if it exists.
    pub fn get_restriction_map(&self, i: usize, j: usize) -> Option<&Vec<Vec<f64>>> {
        self.restriction_maps
            .iter()
            .find(|(src, tgt, _)| (*src, *tgt) == (i, j))
            .map(|(_, _, mat)| mat)
    }
}

fn identity_matrix(n: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n]; n];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

/// Builder for constructing a `CellularSheaf` incrementally.
#[derive(Debug, Default)]
pub struct SheafBuilder {
    graph: Vec<Vec<usize>>,
    stalk_dims: Vec<usize>,
    restriction_maps: Vec<(usize, usize, Vec<Vec<f64>>)>,
}

impl SheafBuilder {
    pub fn add_node(mut self, stalk_dim: usize) -> Self {
        self.graph.push(vec![]);
        self.stalk_dims.push(stalk_dim);
        self
    }

    pub fn add_edge(mut self, i: usize, j: usize, map: Vec<Vec<f64>>) -> Self {
        if i < self.graph.len() && j < self.graph.len() {
            self.graph[i].push(j);
            self.graph[j].push(i);
        }
        // Kept even if a node is unknown, so that `build` reports it.
        self.restriction_maps.push((i, j, map));
        self
    }

    pub fn build(self) -> Result<CellularSheaf, SheafError> {
        if self.stalk_dims.is_empty() {
            return Err(SheafError::EmptySheaf);
        }
        let sheaf = CellularSheaf {
            graph: self.graph,
            stalk_dims: self.stalk_dims,
            restriction_maps: self.restriction_maps,
        };
        sheaf.validate()?;
        Ok(sheaf)
    }
}
