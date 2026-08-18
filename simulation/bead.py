"""
simulation/bead.py

Defines the Peptidoglycan (PG) bead object used throughout the
cell wall simulation.

Author: Anurag Vashisht
Project: Naviclar-AI
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class PGBead:
    """
    Represents one coarse-grained peptidoglycan bead.

    Each bead stores

    • 3D position
    • velocity
    • accumulated force
    • neighbouring beads
    • peptide crosslinks
    • strain/remodeling metadata
    """

    bead_id: int

    position: np.ndarray

    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    force: np.ndarray = field(default_factory=lambda: np.zeros(3))

    mass: float = 1.0

    fixed: bool = False

    neighbors: List["PGBead"] = field(default_factory=list)

    crosslinks: List["Crosslink"] = field(default_factory=list)

    strand_index: Optional[int] = None

    bead_index: Optional[int] = None

    stress: float = 0.0

    strain: float = 0.0

    alive: bool = True

    ####################################################################
    # Utility methods
    ####################################################################

    def reset_force(self) -> None:
        """Reset accumulated force."""

        self.force[:] = 0.0

    def add_force(self, f: np.ndarray) -> None:
        """Accumulate force."""

        self.force += f

    ####################################################################
    # Neighbor management
    ####################################################################

    def add_neighbor(self, bead: "PGBead") -> None:

        if bead not in self.neighbors:
            self.neighbors.append(bead)

    def remove_neighbor(self, bead: "PGBead") -> None:

        if bead in self.neighbors:
            self.neighbors.remove(bead)

    ####################################################################
    # Crosslink management
    ####################################################################

    def add_crosslink(self, crosslink: "Crosslink") -> None:

        if crosslink not in self.crosslinks:
            self.crosslinks.append(crosslink)

    def remove_crosslink(self, crosslink: "Crosslink") -> None:

        if crosslink in self.crosslinks:
            self.crosslinks.remove(crosslink)

    ####################################################################
    # Geometry
    ####################################################################

    def distance_to(self, other: "PGBead") -> float:

        return np.linalg.norm(self.position - other.position)

    def direction_to(self, other: "PGBead") -> np.ndarray:

        vec = other.position - self.position

        norm = np.linalg.norm(vec)

        if norm == 0:
            return np.zeros(3)

        return vec / norm

    ####################################################################
    # Diagnostics
    ####################################################################

    @property
    def radius(self) -> float:
        """Distance from z-axis."""

        return float(np.sqrt(self.position[0] ** 2 + self.position[1] ** 2))

    @property
    def z(self) -> float:

        return float(self.position[2])

    def copy(self) -> "PGBead":
        """
        Deep copy of bead.
        """

        new_bead = PGBead(
            bead_id=self.bead_id,
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            force=self.force.copy(),
            mass=self.mass,
            fixed=self.fixed,
        )

        new_bead.stress = self.stress
        new_bead.strain = self.strain
        new_bead.alive = self.alive
        new_bead.strand_index = self.strand_index
        new_bead.bead_index = self.bead_index

        return new_bead

    ####################################################################

    def __repr__(self) -> str:

        return (
            f"PGBead("
            f"id={self.bead_id}, "
            f"r={self.radius:.2f}, "
            f"z={self.z:.2f})"
        )


# Circular imports only for typing
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simulation.crosslink import Crosslink