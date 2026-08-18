"""
simulation/strand.py

Defines glycan strands consisting of connected peptidoglycan beads.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Iterator
import numpy as np

from simulation.bead import PGBead


@dataclass
class GlycanStrand:
    """
    Represents one glycan strand of the bacterial cell wall.

    A strand is an ordered chain of PG beads connected
    through glycosidic bonds.

    Example

    bead0 ---- bead1 ---- bead2 ---- bead3
    """

    strand_id: int

    beads: List[PGBead] = field(default_factory=list)

    active: bool = True

    ####################################################################
    # Basic Operations
    ####################################################################

    def add_bead(self, bead: PGBead) -> None:
        """
        Append a bead to the strand.
        """

        bead.strand_index = self.strand_id
        bead.bead_index = len(self.beads)

        if self.beads:
            previous = self.beads[-1]

            previous.add_neighbor(bead)
            bead.add_neighbor(previous)

        self.beads.append(bead)

    ####################################################################

    def insert_bead(self, index: int, bead: PGBead):
        """
        Insert bead inside the strand.
        """

        self.beads.insert(index, bead)

        self.update_indices()
        self.rebuild_neighbors()

    ####################################################################

    def remove_bead(self, bead: PGBead):
        """
        Remove a bead.
        """

        if bead not in self.beads:
            return

        self.beads.remove(bead)

        self.update_indices()

        self.rebuild_neighbors()

    ####################################################################
    # Geometry
    ####################################################################

    @property
    def length(self) -> float:
        """
        Physical length of strand.
        """

        if len(self.beads) < 2:
            return 0.0

        total = 0.0

        for i in range(len(self.beads) - 1):

            total += self.beads[i].distance_to(
                self.beads[i + 1]
            )

        return total

    ####################################################################

    @property
    def num_beads(self):

        return len(self.beads)

    ####################################################################

    @property
    def center(self):

        if len(self.beads) == 0:
            return np.zeros(3)

        coords = np.array(
            [b.position for b in self.beads]
        )

        return coords.mean(axis=0)

    ####################################################################

    @property
    def radius(self):

        if len(self.beads) == 0:
            return 0

        return np.mean(
            [b.radius for b in self.beads]
        )

    ####################################################################
    # Neighbor reconstruction
    ####################################################################

    def rebuild_neighbors(self):
        """
        Recreate glycan neighbor relationships.
        """

        for bead in self.beads:
            bead.neighbors.clear()

        for i in range(len(self.beads) - 1):

            a = self.beads[i]
            b = self.beads[i + 1]

            a.add_neighbor(b)
            b.add_neighbor(a)

    ####################################################################

    def update_indices(self):
        """
        Update bead numbering.
        """

        for idx, bead in enumerate(self.beads):

            bead.strand_index = self.strand_id
            bead.bead_index = idx

    ####################################################################
    # Statistics
    ####################################################################

    def average_stress(self):

        if len(self.beads) == 0:
            return 0

        return np.mean(
            [b.stress for b in self.beads]
        )

    ####################################################################

    def average_strain(self):

        if len(self.beads) == 0:
            return 0

        return np.mean(
            [b.strain for b in self.beads]
        )

    ####################################################################

    def alive_fraction(self):

        if len(self.beads) == 0:
            return 0

        alive = sum(
            bead.alive for bead in self.beads
        )

        return alive / len(self.beads)

    ####################################################################
    # Iteration helpers
    ####################################################################

    def __iter__(self) -> Iterator[PGBead]:

        return iter(self.beads)

    ####################################################################

    def __getitem__(self, item):

        return self.beads[item]

    ####################################################################

    def __len__(self):

        return len(self.beads)

    ####################################################################

    def __repr__(self):

        return (
            f"GlycanStrand("
            f"id={self.strand_id}, "
            f"beads={len(self.beads)}, "
            f"length={self.length:.2f})"
        )