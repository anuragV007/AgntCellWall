"""
simulation/config.py

Central configuration for the Naviclar-AI simulation.

All tunable parameters should be modified here instead
of hardcoding values throughout the codebase.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from dataclasses import dataclass


# ============================================================
# Simulation Configuration
# ============================================================

@dataclass
class SimulationConfig:
    """
    Global configuration for a simulation run.
    """

    # --------------------------------------------------------
    # Geometry
    # --------------------------------------------------------

    radius: float = 15.0

    length: float = 50.0

    thickness: float = 5.0

    num_strands: int = 25

    beads_per_strand: int = 50

    # --------------------------------------------------------
    # Crosslinks
    # --------------------------------------------------------

    crosslink_probability: float = 0.90

    crosslink_stiffness: float = 15.0

    crosslink_break_threshold: float = 2.0

    # --------------------------------------------------------
    # Glycan Mechanics
    # --------------------------------------------------------

    glycan_stiffness: float = 10.0

    glycan_rest_length: float = 1.0

    # --------------------------------------------------------
    # Remodeling
    # --------------------------------------------------------

    number_of_enzymes: int = 3

    cleavage_probability: float = 0.05

    synthesis_probability: float = 0.02

    # --------------------------------------------------------
    # Numerical Integration
    # --------------------------------------------------------

    dt: float = 0.01

    damping: float = 0.98

    total_steps: int = 5000

    save_every: int = 20

    # --------------------------------------------------------
    # Pressure
    # --------------------------------------------------------

    enable_pressure: bool = True

    pressure: float = 3.0

    # --------------------------------------------------------
    # Randomness
    # --------------------------------------------------------

    seed: int | None = 42

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    show_live: bool = True

    save_gif: bool = True

    save_mp4: bool = False

    gif_filename: str = "cell_wall.gif"

    mp4_filename: str = "cell_wall.mp4"

    figure_size: tuple = (8, 8)

    dpi: int = 150

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    output_directory: str = "outputs"

    statistics_filename: str = "statistics.csv"

    export_statistics: bool = True

    # --------------------------------------------------------
    # Agentic AI
    # --------------------------------------------------------

    use_agent: bool = False

    planner_name: str = "RandomPlanner"

    reward_name: str = "DefaultReward"

    memory_enabled: bool = False


# ============================================================
# Default Configuration
# ============================================================

CONFIG = SimulationConfig()


# ============================================================
# Helper
# ============================================================

def reset_config() -> SimulationConfig:
    """
    Return a fresh default configuration.
    """

    return SimulationConfig()


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print("Naviclar-AI Configuration\n")

    for key, value in CONFIG.__dict__.items():
        print(f"{key:30s}: {value}")