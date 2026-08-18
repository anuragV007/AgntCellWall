"""
simulation/integrator.py

Numerical integration schemes for Naviclar-AI.

This module updates bead positions and velocities
using different time integration algorithms.

Current:
    • Euler Integrator
    • Velocity Verlet Integrator

Future:
    • Adaptive timestep
    • Langevin Integrator

Author: Anurag Vashisht
Project: Naviclar-AI
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simulation.wall import CellWall

# ============================================================
# Base Integrator
# ============================================================

class Integrator(ABC):
    """
    Abstract base class for all numerical integrators.
    """

    @abstractmethod
    def integrate(
        self,
        wall: CellWall,
        dt: float,
        damping: float = 0.98
    ):
        """
        Advance the simulation by one timestep.
        """
        pass


# ============================================================
# Explicit Euler Integrator
# ============================================================

class EulerIntegrator(Integrator):
    """
    Explicit Euler integration.

    Fast and simple.

    Suitable for early development.
    """

    def integrate(
        self,
        wall: CellWall,
        dt: float,
        damping: float = 0.98
    ):

        for bead in wall.iterate_beads():

            if bead.fixed:
                continue

            acceleration = bead.force / bead.mass

            bead.velocity += acceleration * dt

            bead.velocity *= damping

            bead.position += bead.velocity * dt


# ============================================================
# Velocity Verlet Integrator
# ============================================================

class VelocityVerletIntegrator(Integrator):
    """
    Velocity Verlet integration.

    Better energy conservation than Euler.

    Requires forces to be recomputed outside
    this integrator after every step.
    """

    def integrate(
        self,
        wall: CellWall,
        dt: float,
        damping: float = 0.995
    ):

        for bead in wall.iterate_beads():

            if bead.fixed:
                continue

            acceleration = bead.force / bead.mass

            bead.position += (
                bead.velocity * dt
                + 0.5 * acceleration * dt * dt
            )

            bead.velocity += acceleration * dt

            bead.velocity *= damping


# ============================================================
# Convenience Function
# ============================================================

def integrate_wall(
    wall: CellWall,
    dt: float,
    integrator: Integrator | None = None,
    damping: float = 0.98
):
    """
    Integrate an entire CellWall.

    Parameters
    ----------
    wall
        Cell wall object.

    dt
        Simulation timestep.

    integrator
        Integration algorithm.

    damping
        Velocity damping coefficient.
    """

    if integrator is None:

        integrator = EulerIntegrator()

    integrator.integrate(
        wall=wall,
        dt=dt,
        damping=damping
    )


# ============================================================
# Diagnostics
# ============================================================

def maximum_displacement(
    wall: CellWall,
    previous_positions
):
    """
    Maximum bead displacement after one timestep.
    """

    max_disp = 0.0

    for bead, old_position in zip(
        wall.iterate_beads(),
        previous_positions
    ):

        displacement = np.linalg.norm(
            bead.position - old_position
        )

        max_disp = max(
            max_disp,
            displacement
        )

    return max_disp


def save_positions(
    wall: CellWall
):
    """
    Save bead positions before integration.

    Useful for convergence checks.
    """

    return [

        bead.position.copy()

        for bead in wall.iterate_beads()

    ]


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print("Integrator module loaded successfully.")

    print("Available Integrators:")

    print("  • EulerIntegrator")

    print("  • VelocityVerletIntegrator")