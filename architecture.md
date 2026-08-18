# Architecture

Naviclar-AI is organized into two interacting layers.

## 1. Coarse-grained simulation

`simulation/` contains the mechanical model of the peptidoglycan sacculus:

- `bead.py` — coarse-grained peptidoglycan bead state
- `strand.py` — ordered glycan strands
- `crosslink.py` — peptide crosslinks and spring behavior
- `wall.py` — global cell-wall state and simulation loop
- `builder.py` — cylindrical initial geometry
- `integrator.py` — numerical integration
- `remodeler.py` — enzyme-inspired local remodeling
- `visualization.py` — simulation visualization and animation
- `config.py` — centralized experiment parameters

A simulation step follows the pattern:

```text
Reset forces
    ↓
Glycan spring forces
    ↓
Peptide crosslink forces
    ↓
Turgor-pressure forces (when enabled)
    ↓
Numerical integration
    ↓
Enzyme-mediated remodeling
    ↓
State / diagnostics
```

## 2. Exploratory agentic layer

`agents/` exposes the simulation as a decision environment:

```text
Observation
    ↓
Planner
    ↓
Action
    ↓
Simulation
    ↓
Reward
    ↓
Memory / Logging
    ↺
```

The current prototype includes a multi-agent controller in which three remodeling agents can operate on a shared environment. The agent layer is intentionally modular so planner, reward, and memory strategies can be replaced without rewriting the physics model.
