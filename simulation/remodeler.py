"""
simulation/remodeler.py

Defines remodeling enzymes that move through the
cell wall and modify peptide crosslinks.

Current version:
    Random-walk remodeler

Future version:
    AI Remodel Agent

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import random

from simulation.crosslink import Crosslink
from simulation.strand import GlycanStrand
from simulation.wall import CellWall


@dataclass
class Remodeler:
    """
    Represents a single remodeling enzyme.

    An enzyme is always positioned on one strand
    at one bead.

    Later this class will be controlled by an
    AI decision policy.
    """

    enzyme_id: int

    strand_index: int

    bead_index: int

    cleavage_probability: float = 0.05

    synthesis_probability: float = 0.02

    active: bool = True

    ####################################################################
    # Position
    ####################################################################

    @property
    def current_bead(self):

        return self.wall.strands[self.strand_index].beads[self.bead_index]

    ####################################################################
    # Binding
    ####################################################################

    def bind(self, wall: CellWall):

        self.wall = wall

    ####################################################################
    # Random walk
    ####################################################################

    def move(self):

        if not self.active:
            return

        strand = self.wall.strands[self.strand_index]

        direction = random.choice([-1, 1])

        self.bead_index += direction

        self.bead_index %= len(strand)

    ####################################################################
    # Cleavage
    ####################################################################

    def cleave(self, probability=None):

        bead = self.current_bead

        if len(bead.crosslinks) == 0:
            return False

        if probability is None:
            probability = self.cleavage_probability

        if random.random() > probability:
            return False

        link = random.choice(
            bead.crosslinks
        )

        link.break_link()

        return True

    ####################################################################
    # Synthesis
    ####################################################################

    def synthesize(self, probability=None):

        bead = self.current_bead

        if probability is None:
            probability = self.synthesis_probability

        if random.random() > probability:
            return False

        candidates = []

        for strand in self.wall.strands:

            if strand.strand_id == self.strand_index:
                continue

            nearest = min(
                strand.beads,
                key=lambda b: bead.distance_to(b)
            )

            # Skip partners that are already connected
            already_connected = False

            for existing in bead.crosslinks:

                if (
                    existing.bead1 is nearest
                    or
                    existing.bead2 is nearest
                ):
                    already_connected = True
                    break

            if not already_connected:
                candidates.append(nearest)

        if not candidates:
            return False

        # Choose nearest VALID partner
        partner = min(
            candidates,
            key=lambda b: bead.distance_to(b)
        )

        link = Crosslink(
            bead,
            partner
        )

        self.wall.add_crosslink(link)

        return True

    ####################################################################
    # Single simulation step
    ####################################################################

    def step(self):

        if not self.active:
            return

        self.move()

        self.cleave()

        self.synthesize()

    ####################################################################
    # Diagnostics
    ####################################################################

    def state(self):

        return {
            "enzyme": self.enzyme_id,
            "strand": self.strand_index,
            "bead": self.bead_index,
            "active": self.active
        }

    ####################################################################

    def __repr__(self):

        return (
            "Remodeler("
            f"id={self.enzyme_id}, "
            f"strand={self.strand_index}, "
            f"bead={self.bead_index})"
        )
