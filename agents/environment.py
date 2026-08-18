"""
agents/environment.py

Environment wrapper for the Naviclar-AI simulation.

Acts as the interface between AI agents and the
physics simulator.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from typing import Any, Dict

from simulation.builder import build_cell_wall
from simulation.config import CONFIG
from simulation.integrator import EulerIntegrator
from simulation.integrator import VelocityVerletIntegrator
from agents.planner import ActionType
from simulation.crosslink import Crosslink



class SimulationEnvironment:
    """
    Environment presented to an AI agent.

    Responsibilities

        • Construct simulation
        • Reset simulation
        • Execute one action
        • Advance physics
        • Return observation
        • Return reward
        • Determine episode termination
    """

    def __init__(
        self,
        config=CONFIG,
        integrator=None,
        reward_function=None
    ):

        self.config = config

        self.reward_function = reward_function

        self.integrator = integrator or EulerIntegrator()

        self.wall = None

        self.reset()

    # ----------------------------------------------------------

    def reset(self):
        """
        Start a new episode.
        """

        self.wall = build_cell_wall(
            radius=self.config.radius,
            length=self.config.length,
            thickness=self.config.thickness,
            num_strands=self.config.num_strands,
            beads_per_strand=self.config.beads_per_strand,
            crosslink_probability=self.config.crosslink_probability,
            number_of_enzymes=self.config.number_of_enzymes,
            seed=self.config.seed
        )

        self.wall.validate()

        return self.get_state()

    # ----------------------------------------------------------

    def get_state(self) -> Dict[str, Any]:
        """
        Observation returned to the agent.
        """

        return self.wall.get_state()

    # ----------------------------------------------------------

    def apply_action(self, action):

        if action is None:
            return False

        # ------------------------------------------------------
        # Get enzyme controlled by this action
        # ------------------------------------------------------

        enzyme = self.wall.remodelers[
            action.enzyme_id
        ]

        strand = self.wall.strands[
            enzyme.strand_index
        ]

        # ======================================================
        # DO NOTHING
        # ======================================================

        if action.action_type == ActionType.DO_NOTHING:

            return True

        # ======================================================
        # MOVE LEFT
        # ======================================================

        elif action.action_type == ActionType.MOVE_LEFT:

            enzyme.bead_index = (

                enzyme.bead_index - 1

            ) % len(strand)

            return True

        # ======================================================
        # MOVE RIGHT
        # ======================================================

        elif action.action_type == ActionType.MOVE_RIGHT:

            enzyme.bead_index = (

                enzyme.bead_index + 1

            ) % len(strand)

            return True

        # ======================================================
        # BREAK CROSSLINK
        # ======================================================

        elif action.action_type == ActionType.BREAK_CROSSLINK:

            return bool(
                enzyme.cleave(
                    probability=1.0
                )
            )

        # ======================================================
        # CREATE CROSSLINK
        # ======================================================

        elif action.action_type == ActionType.CREATE_CROSSLINK:

            return bool(
                enzyme.synthesize(
                    probability=1.0
                )
            )

        # ======================================================
        # Unknown action
        # ======================================================

        return False

    def step_agent_action(self, action):

        """
        Execute one agent action without advancing
        the physical simulation.

        This allows multiple agents to act on the
        same shared environment before physics
        is advanced.
        """

        self.apply_action(action)

        observation = self.get_state()

        return (
            observation,
            0.0,
            False,
            self.wall.statistics()
        )
    # ----------------------------------------------------------

    def compute_reward(self):

        if self.reward_function is None:
            return 0.0

        return self.reward_function(self.wall)

    # ----------------------------------------------------------

    def is_done(self):
        """
        Episode termination.
        """

        if self.wall.iteration >= self.config.total_steps:
            return True

        return False

    # ----------------------------------------------------------

    def step(self, action=None):
        """
        One interaction cycle.

        Agent

            ↓

        action

            ↓

        physics

            ↓

        observation

            ↓

        reward
        """

        self.apply_action(action)

        self.wall.step(

            dt=self.config.dt,

            integrator=self.integrator,

            damping=self.config.damping,

            apply_remodeling=False

        )
        # if self.wall.iteration % 100 == 0:
            # print(
            #     self.wall.iteration,
            #     self.wall.average_radius,
            #     self.wall.num_crosslinks
            # )

        observation = self.get_state()

        reward = self.compute_reward()

        done = self.is_done()

        info = self.wall.statistics()

        return observation, reward, done, info

    # ----------------------------------------------------------

    def render(self):
        """
        Placeholder.

        Visualization is handled separately.
        """

        self.wall.print_summary()

    # ----------------------------------------------------------

    def statistics(self):

        return self.wall.statistics()

    # ----------------------------------------------------------

    @property
    def timestep(self):

        return self.wall.iteration

    # ----------------------------------------------------------

    @property
    def simulation_time(self):

        return self.wall.time

    # ----------------------------------------------------------

    def __repr__(self):

        return (
            "SimulationEnvironment("
            f"step={self.wall.iteration}, "
            f"time={self.wall.time:.3f})"
        )


# ============================================================
# Standalone test
# ============================================================

if __name__ == "__main__":

    env = SimulationEnvironment()

    state = env.reset()

    for _ in range(10):

        observation, reward, done, info = env.step()

        print(
            info["iteration"],
            reward,
            done
        )