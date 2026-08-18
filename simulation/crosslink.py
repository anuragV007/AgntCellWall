"""
simulation/crosslink.py

Defines peptide crosslinks connecting peptidoglycan beads.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from simulation.bead import PGBead


@dataclass
class Crosslink:
    """
    Represents a peptide bond between two PG beads.

    The bond behaves like a linear spring
    following Hooke's Law.

    F = k(x - L0)

    where

    k  = spring stiffness
    L0 = rest length
    """

    bead1: PGBead
    bead2: PGBead

    stiffness: float = 5.0

    rest_length: float = None

    break_threshold: float = 2.0

    active: bool = True

    def __post_init__(self):
        """
        Automatically determine equilibrium length
        if not provided.
        """

        if self.rest_length is None:
            self.rest_length = self.current_length()

        self.bead1.add_crosslink(self)
        self.bead2.add_crosslink(self)

    ##############################################################
    # Geometry
    ##############################################################

    def vector(self):

        return self.bead2.position - self.bead1.position

    def current_length(self):

        return float(np.linalg.norm(self.vector()))

    def direction(self):

        vec = self.vector()

        norm = np.linalg.norm(vec)

        if norm == 0:
            return np.zeros(3)

        return vec / norm

    ##############################################################
    # Mechanics
    ##############################################################

    def extension(self):

        return self.current_length() - self.rest_length

    def force_magnitude(self):

        if not self.active:
            return 0.0

        return self.stiffness * self.extension()

    def elastic_energy(self):

        if not self.active:
            return 0.0

        x = self.extension()

        return 0.5 * self.stiffness * x * x

    ##############################################################
    # Force application
    ##############################################################

    def apply_force(self):
        """
        Apply equal and opposite spring force
        to both beads.
        """

        if not self.active:
            return

        direction = self.direction()

        force = self.force_magnitude() * direction

        self.bead1.add_force(force)

        self.bead2.add_force(-force)

    ##############################################################
    # Failure mechanics
    ##############################################################

    def should_break(self):

        return abs(self.extension()) > self.break_threshold

    def break_link(self):
        """
        Remove this peptide crosslink.
        """

        if not self.active:
            return

        self.active = False

        self.bead1.remove_crosslink(self)

        self.bead2.remove_crosslink(self)

    def repair(self):
        """
        Reactivate the crosslink.
        """

        if self.active:
            return

        self.active = True

        self.bead1.add_crosslink(self)

        self.bead2.add_crosslink(self)

    ##############################################################
    # Diagnostics
    ##############################################################

    @property
    def strain(self):

        return self.extension() / self.rest_length

    @property
    def stress(self):

        return self.force_magnitude()

    ##############################################################

    def __repr__(self):

        return (
            "Crosslink("
            f"{self.bead1.bead_id}"
            " <-> "
            f"{self.bead2.bead_id}, "
            f"L={self.current_length():.2f}, "
            f"active={self.active})"
        )