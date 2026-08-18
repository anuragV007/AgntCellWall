"""
simulation/main.py

Main entry point for the Naviclar-AI simulator.

Workflow

Configuration
      ↓
Build Cell Wall
      ↓
Create Integrator
      ↓
Simulation Loop
      ↓
Visualization
      ↓
Statistics

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

import time

from simulation.builder import build_cell_wall
from simulation.config import CONFIG
from simulation.integrator import EulerIntegrator
from simulation.integrator import VelocityVerletIntegrator


# ==========================================================
# Optional visualization import
# ==========================================================

try:
    from simulation.visualization import SimulationVisualizer

    VISUALIZATION_AVAILABLE = True

except ImportError:

    VISUALIZATION_AVAILABLE = False


# ==========================================================
# Simulator
# ==========================================================

class Simulation:

    """
    Controls one complete simulation run.
    """

    def __init__(self, config=CONFIG):

        self.config = config

        self.wall = build_cell_wall(
            radius=config.radius,
            length=config.length,
            thickness=config.thickness,
            num_strands=config.num_strands,
            beads_per_strand=config.beads_per_strand,
            crosslink_probability=config.crosslink_probability,
            number_of_enzymes=config.number_of_enzymes,
            seed=config.seed,
        )

        self.integrator = EulerIntegrator()

        self.statistics = []

        self.visualizer = None

        if VISUALIZATION_AVAILABLE:

            self.visualizer = SimulationVisualizer(config)

    # ======================================================

    def initialize(self):

        print()

        print("=" * 60)

        print("Naviclar-AI")

        print("=" * 60)

        print()

        self.wall.print_summary()

    # ======================================================

    def simulation_step(self):

        self.wall.step(
            dt=self.config.dt,
            integrator=self.integrator,
            damping=self.config.damping
        )

    # ======================================================

    def record_statistics(self):

        self.statistics.append(

            self.wall.export_statistics()

        )

    # ======================================================

    def visualize(self):

        if self.visualizer is None:
            return

        self.visualizer.capture(self.wall)

    # ======================================================

    def print_progress(self, step):

        if step % 100 == 0:

            stats = self.wall.statistics()

            print(

                f"Step {step:5d}"

                f" | Radius {stats['average_radius']:.2f}"

                f" | Length {stats['length']:.2f}"

                f" | Crosslinks {stats['num_crosslinks']}"

                f" | Energy {stats['total_energy']:.3f}"

            )

    # ======================================================

    def finalize(self):

        print()

        print("=" * 60)

        print("Simulation Finished")

        print("=" * 60)

        print()

        self.wall.print_summary()

        if self.visualizer is not None:

            if self.config.save_gif:

                self.visualizer.save_gif()

            if self.config.save_mp4:

                self.visualizer.save_mp4()

    # ======================================================

    def run(self):

        self.initialize()

        start = time.time()

        for step in range(self.config.total_steps):

            self.simulation_step()

            self.record_statistics()

            self.visualize()

            self.print_progress(step)

        end = time.time()

        print()

        print(f"Runtime : {end-start:.2f} seconds")

        print()

        self.finalize()


# ==========================================================
# Helper
# ==========================================================

def run_simulation():

    sim = Simulation()

    sim.run()

    return sim


# ==========================================================
# Standalone Execution
# ==========================================================

if __name__ == "__main__":

    run_simulation()