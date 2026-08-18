"""
simulation/wall.py

Defines the CellWall object that stores the complete
peptidoglycan sacculus.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from simulation.bead import PGBead
from simulation.strand import GlycanStrand
from simulation.crosslink import Crosslink
from simulation.integrator import integrate_wall


class CellWall:
    """
    Complete bacterial cell wall.

    Owns

        • Glycan strands
        • Crosslinks
        • Remodelers
        • Global geometry

    Other modules (mechanics, pressure, visualization,
    statistics, AI agents) interact through this class.
    """

    ############################################################
    # Constructor
    ############################################################

    def __init__(
        self,
        radius: float,
        length: float,
        thickness: float = 5.0,
    ):

        self.radius = radius

        self.length = length

        self.thickness = thickness

        self.strands: List[GlycanStrand] = []

        self.crosslinks: List[Crosslink] = []

        self.remodelers = []

        self.time = 0.0

        self.iteration = 0

    ############################################################
    # Add Objects
    ############################################################

    def add_strand(
        self,
        strand: GlycanStrand
    ):

        self.strands.append(strand)

    ############################################################

    def add_crosslink(
        self,
        crosslink: Crosslink
    ):

        self.crosslinks.append(crosslink)

    ############################################################

    def add_remodeler(
        self,
        remodeler
    ):

        remodeler.bind(self)

        self.remodelers.append(remodeler)

    ############################################################
    # Remove Objects
    ############################################################

    def remove_crosslink(
        self,
        crosslink: Crosslink
    ):

        if crosslink in self.crosslinks:

            crosslink.break_link()

            self.crosslinks.remove(crosslink)

    ############################################################

    def remove_strand(
        self,
        strand: GlycanStrand
    ):

        if strand in self.strands:

            self.strands.remove(strand)

    ############################################################
    # Access Helpers
    ############################################################

    @property
    def beads(self) -> List[PGBead]:
        """
        Flatten all strands into a single bead list.
        """

        return [
            bead
            for strand in self.strands
            for bead in strand
        ]

    ############################################################

    @property
    def num_beads(self):

        return len(self.beads)

    ############################################################

    @property
    def num_strands(self):

        return len(self.strands)

    ############################################################

    @property
    def num_crosslinks(self):

        return len(
            [
                c
                for c in self.crosslinks
                if c.active
            ]
        )

    ############################################################
    # Geometry
    ############################################################

    @property
    def average_radius(self):

        if self.num_beads == 0:
            return 0.0

        return np.mean(
            [
                bead.radius
                for bead in self.beads
            ]
        )

    ############################################################

    @property
    def maximum_radius(self):

        if self.num_beads == 0:
            return 0.0

        return max(
            bead.radius
            for bead in self.beads
        )

    ############################################################

    @property
    def minimum_radius(self):

        if self.num_beads == 0:
            return 0.0

        return min(
            bead.radius
            for bead in self.beads
        )

    ############################################################

    @property
    def current_length(self):

        if self.num_beads == 0:
            return 0.0

        z = [
            bead.position[2]
            for bead in self.beads
        ]

        return max(z) - min(z)

    ############################################################

    @property
    def center(self):

        if self.num_beads == 0:
            return np.zeros(3)

        coords = np.array(
            [
                bead.position
                for bead in self.beads
            ]
        )

        return coords.mean(axis=0)

    ############################################################
    # Lookup Utilities
    ############################################################

    def get_strand(
        self,
        strand_id: int
    ) -> Optional[GlycanStrand]:

        for strand in self.strands:

            if strand.strand_id == strand_id:
                return strand

        return None

    ############################################################

    def get_bead(
        self,
        strand_index: int,
        bead_index: int
    ) -> PGBead:

        return self.strands[strand_index].beads[
            bead_index
        ]

    ############################################################

    def nearest_bead(
        self,
        position: np.ndarray
    ) -> PGBead:

        return min(
            self.beads,
            key=lambda bead:
            np.linalg.norm(
                bead.position - position
            )
        )

    ############################################################
    # Iterators
    ############################################################

    def iterate_beads(self):

        for strand in self.strands:

            for bead in strand:

                yield bead

    ############################################################

    def iterate_crosslinks(self):

        for link in self.crosslinks:

            if link.active:

                yield link

    ############################################################

    def iterate_strands(self):

        for strand in self.strands:

            yield strand
    ############################################################
    # Force Management
    ############################################################

    def reset_forces(self):
        """
        Reset accumulated forces on every bead.
        """

        for bead in self.iterate_beads():
            bead.reset_force()

    ############################################################

    def apply_crosslink_forces(self):
        """
        Apply spring forces from all active peptide crosslinks.
        """

        for link in self.iterate_crosslinks():
            link.apply_force()

    ############################################################

    def apply_glycan_forces(self, stiffness: float = 10.0):
        """
        Apply Hookean spring forces between neighboring
        beads belonging to the same glycan strand.
        """

        for strand in self.strands:

            for i in range(len(strand) - 1):

                bead1 = strand[i]
                bead2 = strand[i + 1]

                displacement = bead2.position - bead1.position

                distance = np.linalg.norm(displacement)

                if distance == 0:
                    continue

                direction = displacement / distance

                rest_length = 1.0

                extension = distance - rest_length

                force = stiffness * extension * direction

                bead1.add_force(force)

                bead2.add_force(-force)

    ############################################################

    def apply_pressure(self, pressure_model):
        """
        Delegate pressure computation to pressure.py.

        Parameters
        ----------
        pressure_model
            Object exposing

                apply(CellWall)
        """

        pressure_model.apply(self)

    ############################################################
    # Integration
    ############################################################

    def integrate(
        self,
        dt: float,
        integrator=None,
        damping: float = 0.98
    ):
        integrate_wall(
            wall=self,
            dt=dt,
            integrator=integrator,
            damping=damping
        )

    ############################################################
    # Remodeling
    ############################################################

    def remodel(self):
        """
        Execute one remodeling step for all enzymes.
        """

        for enzyme in self.remodelers:

            enzyme.step()

    ############################################################
    # Simulation Step
    ############################################################

    def step(
        self,
        dt,
        integrator=None,
        pressure_model=None,
        apply_remodeling=True,
        damping=0.98
    ):
        """
        Perform one complete simulation iteration.

        Workflow

            Reset Forces
                    ↓
            Glycan Springs
                    ↓
            Crosslinks
                    ↓
            Pressure
                    ↓
            Integrate
                    ↓
            Remodeling
        """

        self.reset_forces()

        self.apply_glycan_forces()

        self.apply_crosslink_forces()

        if pressure_model is not None:

            self.apply_pressure(
                pressure_model
            )

        self.integrate(
            dt=dt,
            integrator=integrator,
            damping=damping
        )

        if apply_remodeling:

            self.remodel()

        self.time += dt

        self.iteration += 1

    ############################################################
    # Energy
    ############################################################

    @property
    def elastic_energy(self):
        """
        Elastic energy stored in peptide crosslinks.
        """

        return sum(
            link.elastic_energy()
            for link in self.iterate_crosslinks()
        )

    ############################################################

    @property
    def kinetic_energy(self):
        """
        Total kinetic energy of all beads.
        """

        total = 0.0

        for bead in self.iterate_beads():

            total += (
                0.5
                * bead.mass
                * np.dot(
                    bead.velocity,
                    bead.velocity
                )
            )

        return total

    ############################################################

    @property
    def total_energy(self):
        """
        Mechanical energy.
        """

        return (
            self.elastic_energy
            + self.kinetic_energy
        )

    ############################################################
    # Convenience Utilities
    ############################################################

    def clear_inactive_crosslinks(self):
        """
        Remove broken crosslinks from memory.
        """

        self.crosslinks = [
            link
            for link in self.crosslinks
            if link.active
        ]

    ############################################################

    def update(self, dt, pressure_model=None):
        """
        Convenience alias.

        Equivalent to

            wall.step(...)
        """

        self.step(
            dt=dt,
            pressure_model=pressure_model
        )
    ############################################################
    # Statistics
    ############################################################

    def statistics(self) -> dict:
        """
        Return a snapshot of the current simulation state.
        """

        return {
            "time": self.time,
            "iteration": self.iteration,
            "num_strands": self.num_strands,
            "num_beads": self.num_beads,
            "num_crosslinks": self.num_crosslinks,
            "average_radius": self.average_radius,
            "maximum_radius": self.maximum_radius,
            "minimum_radius": self.minimum_radius,
            "length": self.current_length,
            "elastic_energy": self.elastic_energy,
            "kinetic_energy": self.kinetic_energy,
            "total_energy": self.total_energy,
        }

    ############################################################

    def print_summary(self):
        """
        Print a concise summary of the simulation.
        """

        stats = self.statistics()

        print("\n========== Cell Wall Summary ==========")

        for key, value in stats.items():

            if isinstance(value, float):
                print(f"{key:20s}: {value:.4f}")
            else:
                print(f"{key:20s}: {value}")

        print("=======================================\n")

    ############################################################
    # Validation
    ############################################################

    def validate(self):
        """
        Perform consistency checks on the model.
        """

        # Ensure every bead belongs to exactly one strand

        for strand in self.strands:

            for bead in strand:

                if bead.strand_index != strand.strand_id:

                    raise ValueError(
                        f"Bead {bead.bead_id} has incorrect strand index."
                    )

        # Ensure every active crosslink exists on both beads

        for link in self.iterate_crosslinks():

            if link not in link.bead1.crosslinks:

                raise ValueError(
                    "Crosslink missing from bead1."
                )

            if link not in link.bead2.crosslinks:

                raise ValueError(
                    "Crosslink missing from bead2."
                )

        return True

    ############################################################
    # Serialization
    ############################################################

    def to_dict(self):
        """
        Export simulation state to a Python dictionary.
        """

        return {

            "radius": self.radius,

            "length": self.length,

            "thickness": self.thickness,

            "time": self.time,

            "iteration": self.iteration,

            "strands": [

                {

                    "strand_id": strand.strand_id,

                    "beads": [

                        {

                            "id": bead.bead_id,

                            "position": bead.position.tolist(),

                            "velocity": bead.velocity.tolist(),

                            "stress": bead.stress,

                            "strain": bead.strain,

                        }

                        for bead in strand

                    ]

                }

                for strand in self.strands

            ],

            "crosslinks": [

                {

                    "bead1": link.bead1.bead_id,

                    "bead2": link.bead2.bead_id,

                    "active": link.active,

                    "rest_length": link.rest_length,

                    "stiffness": link.stiffness

                }

                for link in self.crosslinks

            ]
        }

    ############################################################

    def export_statistics(self):
        """
        Lightweight statistics dictionary suitable for CSV logging.
        """

        return {

            "iteration": self.iteration,

            "time": self.time,

            "radius": self.average_radius,

            "length": self.current_length,

            "crosslinks": self.num_crosslinks,

            "elastic_energy": self.elastic_energy,

            "kinetic_energy": self.kinetic_energy,

            "total_energy": self.total_energy

        }

    ############################################################
    # Utility
    ############################################################

    def __len__(self):

        return self.num_beads

    ############################################################

    def __iter__(self):

        return self.iterate_beads()

    ############################################################

    def __contains__(self, bead):

        return bead in self.beads

    ############################################################

    def __repr__(self):

        return (
            "CellWall("
            f"strands={self.num_strands}, "
            f"beads={self.num_beads}, "
            f"crosslinks={self.num_crosslinks}, "
            f"radius={self.average_radius:.2f}, "
            f"length={self.current_length:.2f})"
        )

    ############################################################
    # Future AI Hooks
    ############################################################

    def get_state(self):
        """
        Returns the complete wall state for an AI agent.

        This method will later be consumed by
        PlannerAgent, MonitorAgent and OptimizerAgent.
        """

        return self.to_dict()

    ############################################################

    def apply_action(self, action):
        """
        Placeholder for future agent actions.

        Example actions

            BREAK_CROSSLINK
            CREATE_CROSSLINK
            INSERT_BEAD
            REMOVE_BEAD
            MOVE_REMODELER

        Agent integration will extend this method.
        """

        raise NotImplementedError(
            "Agent actions not implemented yet."
        )