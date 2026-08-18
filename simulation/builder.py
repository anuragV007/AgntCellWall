"""
simulation/builder.py

Creates the initial bacterial peptidoglycan sacculus.

This module is responsible ONLY for constructing the
initial geometry.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

import numpy as np

from simulation.wall import CellWall
from simulation.bead import PGBead
from simulation.strand import GlycanStrand
from simulation.crosslink import Crosslink
from simulation.remodeler import Remodeler


# ============================================================
# Internal Helpers
# ============================================================

def create_cylindrical_strand(
    strand_id: int,
    radius: float,
    length: float,
    beads_per_strand: int,
    theta: float,
) -> GlycanStrand:
    """
    Construct one glycan strand positioned on a cylinder.
    """

    strand = GlycanStrand(strand_id=strand_id)

    z_values = np.linspace(
        -length / 2,
        length / 2,
        beads_per_strand
    )

    for bead_index, z in enumerate(z_values):

        x = radius * np.cos(theta)
        y = radius * np.sin(theta)

        global_bead_id = (
            strand_id * beads_per_strand
            + bead_index
        )

        bead = PGBead(
            bead_id=global_bead_id,
            position=np.array([x, y, z], dtype=float),
            strand_index=strand_id,
            bead_index=bead_index
        )

        strand.add_bead(bead)

    strand.rebuild_neighbors()

    return strand


# ============================================================
# Crosslink Creation
# ============================================================

def connect_adjacent_strands(
    wall: CellWall,
    stiffness: float = 15.0,
    break_threshold: float = 2.0,
    probability: float = 0.90,
    rng=None
):
    """
    Crosslink every strand to the next strand around the cylinder.
    """

    num_strands = wall.num_strands

    if num_strands < 2:
        return

    for i in range(num_strands):

        strand_a = wall.strands[i]
        strand_b = wall.strands[(i + 1) % num_strands]

        n = min(len(strand_a), len(strand_b))

        for bead_index in range(n):
            if rng is not None:
                if rng.random() > probability:
                    continue

            bead1 = strand_a[bead_index]
            bead2 = strand_b[bead_index]

            link = Crosslink(
                bead1=bead1,
                bead2=bead2,
                stiffness=stiffness,
                break_threshold=break_threshold
            )

            wall.add_crosslink(link)


# ============================================================
# Remodelers
# ============================================================

def add_initial_remodelers(
    wall: CellWall,
    number_of_enzymes: int,
    rng
):
    """
    Spawn remodeling enzymes on random strands.
    """

    if wall.num_strands == 0:
        return
    for enzyme_id in range(number_of_enzymes):

        strand_index = rng.integers(
            0,
            wall.num_strands
        )

        strand = wall.strands[strand_index]

        bead_index = rng.integers(
            0,
            len(strand)
        )

        enzyme = Remodeler(
            enzyme_id=enzyme_id,
            strand_index=int(strand_index),
            bead_index=int(bead_index)
        )

        wall.add_remodeler(enzyme)


# ============================================================
# Public Builder
# ============================================================

def build_cell_wall(
    radius: float = 15.0,
    length: float = 50.0,
    thickness: float = 5.0,
    num_strands: int = 25,
    beads_per_strand: int = 50,
    add_crosslinks: bool = True,
    crosslink_probability: float = 0.90,
    number_of_enzymes: int = 3,
    seed: int | None = None,
) -> CellWall:
    """
    Construct the complete initial sacculus.

    Returns
    -------
    CellWall
    """

    wall = CellWall(
        radius=radius,
        length=length,
        thickness=thickness
    )

    rng = np.random.default_rng(seed)

    angles = np.linspace(
        0,
        2 * np.pi,
        num_strands,
        endpoint=False
    )

    for strand_id, theta in enumerate(angles):

        strand = create_cylindrical_strand(
            strand_id=strand_id,
            radius=radius,
            length=length,
            beads_per_strand=beads_per_strand,
            theta=theta
        )

        wall.add_strand(strand)

    if add_crosslinks:

        connect_adjacent_strands(
            wall,
            probability=crosslink_probability,
            rng=rng
        )

    if number_of_enzymes > 0:

        add_initial_remodelers(
            wall,
            number_of_enzymes,
            rng
        )

    return wall


# ============================================================
# Convenience Constructor
# ============================================================

def default_cell_wall() -> CellWall:
    """
    Returns the default cell wall used in experiments.
    """

    return build_cell_wall()


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    wall = build_cell_wall()

    print(wall)

    print()

    wall.print_summary()