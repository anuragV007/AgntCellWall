# Naviclar-AI

### Agentic remodeling of a coarse-grained bacterial cell wall

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)](#status)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A research prototype that combines a coarse-grained mechanical model of the bacterial peptidoglycan cell wall with enzyme-inspired local remodeling and an exploratory multi-agent decision-making layer.

---

## Why this project?

Bacterial cell-wall growth is not simply uniform expansion. The peptidoglycan sacculus must deform under mechanical stress while material is locally inserted, crosslinked, and removed.

**Naviclar-AI** explores this problem computationally by bringing together two ideas:

1. **A coarse-grained cell-wall simulator** that represents the wall as glycan strands, peptidoglycan beads, peptide crosslinks, mechanical forces, turgor pressure, and numerical integration.
2. **An agentic remodeling layer** that treats local remodeling as a sequential decision problem: observe the wall, choose an action, modify the system, evaluate the outcome, and retain the interaction history.

The project is intended as a research and experimentation framework rather than a production biological simulator.

---

## Project highlights

- Built a **cylindrical coarse-grained peptidoglycan sacculus** from interconnected glycan strands.
- Implemented **Hookean glycan and peptide-crosslink mechanics**.
- Added **radial and longitudinal expansion under turgor pressure**.
- Implemented enzyme-inspired remodeling operations corresponding to:
  - **TGase** — insertion of new peptidoglycan material.
  - **TPase** — creation of new peptide crosslinks.
  - **EPase** — removal of selected existing crosslinks.
- Implemented **enzyme movement through the cell-wall mesh**.
- Exposed the simulator as an **agent environment** with observations, actions, rewards, memory, and logging.
- Implemented a **multi-agent controller** for three remodeling agents operating on a shared environment.
- Added modular **planner, reward, memory, decision, and logging** components so the decision layer can be extended without rewriting the simulator.
- Generated quantitative diagnostics for **crosslinks, radius, length, actions, rewards, and enzyme activity**.

The internship work established local enzyme-mediated remodeling and an exploratory agentic framework; maintaining mesh stability during aggressive remodeling remains an important research challenge.

---

## Visual overview

> **Add the final simulation GIF here before publishing:** `assets/cellwall-remodeling.gif`

![Cell-wall remodeling animation](assets/cellwall-remodeling.gif)

The intended showcase sequence is:

```text
Initial cylindrical mesh
        ↓
Turgor-driven deformation
        ↓
Enzyme movement
        ↓
New material insertion
        ↓
New crosslink formation
        ↓
Selected crosslink cleavage
        ↓
Mechanical relaxation / remodeling
```

---

## System architecture

```text
                    ┌──────────────────────────┐
                    │     Cell-Wall State      │
                    │ beads / strands / links  │
                    │ stress / strain / shape │
                    └────────────┬─────────────┘
                                 │ observation
                                 ▼
                    ┌──────────────────────────┐
                    │        Environment       │
                    │ simulation ↔ agent API   │
                    └────────────┬─────────────┘
                                 │
                         ┌───────▼───────┐
                         │    Planner    │
                         │ action choice │
                         └───────┬───────┘
                                 │ action
                                 ▼
                 ┌───────────────────────────────┐
                 │       Cell-Wall Simulator     │
                 │                               │
                 │  glycan springs               │
                 │  peptide crosslinks           │
                 │  turgor pressure              │
                 │  numerical integration        │
                 │  enzyme remodeling            │
                 └──────────────┬────────────────┘
                                │ new state
                   ┌────────────┴─────────────┐
                   ▼                          ▼
             ┌───────────┐              ┌───────────┐
             │  Reward   │              │  Memory   │
             │ evaluation│              │  history  │
             └─────┬─────┘              └─────┬─────┘
                   └──────────────┬───────────┘
                                  ▼
                              Next step
```

See [`docs/architecture.md`](docs/architecture.md) for the module-level breakdown.

---

## Repository structure

```text
naviclar-ai/
│
├── agents/
│   ├── decision_agent.py       # high-level observe → plan → act loop
│   ├── environment.py          # interface between agents and simulator
│   ├── logger.py               # experiment logging
│   ├── memory.py               # transition/history memory
│   ├── multi_agent.py           # shared-environment multi-agent control
│   ├── planner.py               # action space and planner strategies
│   ├── remodeling_agent.py      # individual remodeling agent
│   └── reward.py                 # pluggable reward functions
│
├── simulation/
│   ├── bead.py                  # coarse-grained PG bead
│   ├── builder.py               # initial cylindrical wall construction
│   ├── config.py                # centralized parameters
│   ├── crosslink.py             # peptide crosslinks
│   ├── integrator.py            # numerical integration
│   ├── main.py                  # physics simulation entry point
│   ├── remodeler.py              # enzyme-inspired remodeling
│   ├── strand.py                # glycan strand representation
│   ├── visualization.py         # plots / GIF / MP4 generation
│   └── wall.py                   # global cell-wall model
│
├── notebooks/
│   ├── cellwall_v1.ipynb        # development / baseline stage
│   ├── cellwall_v2.ipynb        # longitudinal expansion stage
│   └── cellwall_v3.ipynb        # later simulation experiments
│
├── outputs/
│   └── plots/                   # curated result figures
│
├── assets/                      # showcase visuals for the README
├── docs/architecture.md
├── tests/test_smoke.py
├── plot_results.py
├── run_agent.py
├── requirements.txt
├── pyproject.toml
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/naviclar-ai.git
cd naviclar-ai
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the physics simulation

From the repository root:

```bash
python -m simulation.main
```

### 5. Run the exploratory multi-agent experiment

```bash
python run_agent.py
```

The experiment logs agent interactions and can produce plots/animations depending on the configuration in `simulation/config.py`.

### 6. Generate plots

```bash
python plot_results.py
```

---

## The cell-wall model

The simulator uses a coarse-grained representation in which the peptidoglycan wall is discretized into beads arranged along cylindrical glycan strands.

### Mechanical components

**Glycan connectivity**

Neighboring beads on each strand are connected through spring-like interactions. The basic force follows Hooke's law:

\[
F = k\Delta x
\]

**Peptide crosslinks**

Crosslinks connect beads on neighboring strands and contribute additional elastic forces. Crosslinks can also be created or removed during remodeling.

**Turgor pressure**

An internal pressure term drives deformation of the cylindrical wall. The implementation was extended to produce both radial and longitudinal expansion.

**Numerical integration**

The simulator includes Euler and Velocity-Verlet integration interfaces for advancing the bead dynamics.

---

## Enzyme-inspired remodeling

The remodeling layer models local enzyme activity rather than treating growth as a global geometric operation.

| Biological role | Computational operation |
|---|---|
| TGase | Insert a new peptidoglycan bead into a glycan strand |
| TPase | Create a peptide crosslink between neighboring strands |
| EPase | Remove a selected existing peptide crosslink |
| Enzyme movement | Move the remodeling complex through the local mesh |

The conceptual remodeling loop is:

```text
Select enzyme
     ↓
Move locally
     ↓
Insert new material
     ↓
Create crosslink
     ↓
Remove selected old crosslink
     ↓
Relax / continue simulation
```

This local mechanism is useful because it lets the simulation investigate how microscopic remodeling decisions affect global wall geometry and mechanical stability.

---

## Agentic decision layer

The agentic component frames remodeling as a sequential control problem.

### Observation

The environment exposes simulation state such as geometry and crosslink-related information to the agent.

### Action space

The planner defines actions including movement and structural operations such as creating or breaking crosslinks.

### Planner

Planner strategies are separated behind a common interface so that heuristic, optimization-based, reinforcement-learning, or future model-based planners can be added independently.

### Reward

The reward module evaluates changes in the wall state. The current implementation uses differential state-based evaluation rather than claiming a biologically validated objective.

### Memory

Agent memory stores state-action-reward transitions and supports analysis of previously visited remodeling states.

### Multi-agent control

`MultiAgentController` coordinates three remodeling agents operating on a shared cell-wall environment, enabling experiments with decentralized local decisions and shared physical consequences.

---

## Experimental outputs

The analysis scripts can track:

- cell-wall radius
- cell-wall length
- number of active crosslinks
- remodeling actions
- enzyme activity
- reward over simulation steps
- cumulative reward across agents

Representative figures can be stored under `outputs/plots/`.

For the public repository, prefer committing **final, interpretable figures** rather than every raw simulation artifact.

---

## Research context

This implementation builds on the coarse-grained bacterial cell-wall growth framework discussed in:

> Nguyen et al. (2015), *Coarse-grained simulations of bacterial cell-wall growth reveal that local coordination alone can be sufficient for robust growth.*

The repository is an implementation/extension project and should not be read as a reproduction of every component of the reference model.

---

## Current status

### Implemented

- [x] Cylindrical coarse-grained cell-wall construction
- [x] Glycan strands and peptidoglycan beads
- [x] Peptide crosslinks
- [x] Hookean mechanical interactions
- [x] Turgor-pressure deformation
- [x] Longitudinal expansion
- [x] Enzyme movement
- [x] Local material insertion
- [x] Crosslink creation and removal
- [x] Simulation visualization
- [x] Agent environment
- [x] Planner / reward / memory abstractions
- [x] Multi-agent remodeling controller
- [x] Experiment logging and analysis

### Known limitations

- Remodeling can destabilize the mesh under some parameter combinations.
- The biological parameters are not presented as quantitatively calibrated to a specific organism.
- The agentic layer is an exploratory research prototype, not a validated biological decision-making model.
- Reward design currently serves as a computational proxy for stability and requires further scientific validation.

These limitations are important: the goal is to provide a transparent experimentation framework rather than overstate biological conclusions.

---

## Roadmap

- [ ] Add robust mesh/topology constraints during local remodeling
- [ ] Improve collision and neighborhood handling
- [ ] Add stronger stress/strain observables to the agent state
- [ ] Compare fixed-rule, heuristic, and learned remodeling policies
- [ ] Add controlled ablation experiments
- [ ] Quantify stability, growth rate, and remodeling efficiency
- [ ] Add reproducible experiment configuration files
- [ ] Add automated tests for topology-preserving remodeling
- [ ] Evaluate learned planners against rule-based baselines

---

## Reproducibility

Experiments are configured centrally through `simulation/config.py`. The default configuration includes a fixed random seed, making deterministic behavior easier to reproduce when the underlying numerical path is deterministic.

For serious experiments, record:

```text
configuration
random seed
integrator
number of strands
beads per strand
pressure parameters
crosslink parameters
remodeling probabilities
agent/planner configuration
reward configuration
```

Do not treat a single GIF or a single simulation trajectory as evidence of general biological behavior; use repeated runs and controlled comparisons for scientific claims.

---

## Development

Run the smoke tests with:

```bash
pip install pytest
pytest
```

Keep generated artifacts out of source control unless they are intentionally selected as reproducible project outputs.

---

## Acknowledgements

Developed during an internship/research project at **IIT Delhi** under the guidance of **Prof. Garima Rani**, as an extension of coarse-grained bacterial cell-wall modeling toward enzyme-mediated remodeling and exploratory agentic decision-making.

---

## License

MIT License. See [`LICENSE`](LICENSE).

---

## Author

**Anurag Vashisht**  
M.Tech Computer Science & Engineering, IIT Roorkee

If you find the framework useful, feel free to ⭐ the repository or open an issue with ideas for extending the remodeling model.
