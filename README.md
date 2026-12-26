# sheaf-coherence

Cellular sheaf coherence for multi-agent belief alignment.

Each agent holds a vector. Each directed edge `(i, j)` has a matrix `F`, and the
edge agrees when `F x_i = x_j`.

```rust
use sheaf_coherence::{AgentBelief, AgentSheaf};

let agents = vec![
    AgentBelief::new("alice", vec![1.0, 0.0], 0.9),
    AgentBelief::new("bob", vec![1.0, 0.0], 0.8),
    AgentBelief::new("carol", vec![0.0, 1.0], 0.7),
];
let coherence = AgentSheaf::complete(agents).unwrap().coherence().unwrap();
assert!(coherence.alignment < 1.0);
```

`alignment` is `1 / (1 + d)`, where `d` is the root mean square edge
disagreement, weighted by confidence. It depends on the units of the beliefs.

Matrices are dense, so the total dimension is limited to 512.

## Install

```bash
cargo add sheaf-coherence
```

## Version history

See crates.io and `CHANGELOG.md`.

## License

MIT
