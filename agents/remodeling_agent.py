"""
agents/remodeling_agent.py

Autonomous enzyme-inspired remodeling agent
for Naviclar-AI.

Each agent owns:
    • one remodeling enzyme
    • one planner
    • one reward function
    • one memory
    • one action history

The agents operate on a shared cell-wall environment.
"""

from __future__ import annotations

from agents.planner import build_planner
from agents.reward import build_reward
from agents.memory import AgentMemory


class RemodelingAgent:

    def __init__(
        self,
        agent_id,
        enzyme,
        environment,
        planner_name="bio",
        reward_name="default"
    ):

        self.agent_id = agent_id

        self.enzyme = enzyme

        self.environment = environment

        # Each agent gets its OWN planner.
        self.planner = build_planner(
            planner_name
        )

        # Each agent gets its OWN reward function.
        self.reward_function = build_reward(
            reward_name
        )

        # Each agent gets its OWN memory.
        self.memory = AgentMemory()

        self.total_reward = 0.0

        self.action_count = 0

        self.history = []

    # ==========================================================
    # Observation
    # ==========================================================

    def observe(self):

        bead = self.enzyme.current_bead

        return {

            "agent_id": self.agent_id,

            "enzyme_id": self.enzyme.enzyme_id,

            "strand": self.enzyme.strand_index,

            "bead": self.enzyme.bead_index,

            "crosslinks": len(
                bead.crosslinks
            ),

            "stress": bead.stress,

            "strain": bead.strain,

            "radius": bead.radius,

            "z": bead.z,

            "neighbor_count": len(
                bead.neighbors
            )

        }

    # ==========================================================
    # Decision
    # ==========================================================

    def decide(self):

        action = self.planner.plan_for_enzyme(
            self.environment,
            self.enzyme
        )

        return action

    # ==========================================================
    # Execute
    # ==========================================================

    def execute(self, action):

        before_state = self.observe()

        next_state, _, _, _ = (
            self.environment.step_agent_action(
                action
            )
        )

        return before_state, next_state

    # ==========================================================
    # Reward
    # ==========================================================

    def calculate_reward(
        self,
        action,
        before_state,
        after_state,
        action_success
    ):

        reward = 0.0

        # ======================================================
        # Failed action penalty
        # ======================================================

        if not action_success:

            reward -= 2.0

        # ======================================================
        # Successful action
        # ======================================================

        else:

            reward += 0.25

        # ======================================================
        # Action-specific biological reward
        # ======================================================

        if action.action_type.name == "CREATE_CROSSLINK":

            if action_success:

                reward += 8.0

        elif action.action_type.name == "BREAK_CROSSLINK":

            if action_success:

                # Breaking is useful only when the local
                # region was relatively well connected.
                if before_state["crosslinks"] >= 3:

                    reward += 4.0

                else:

                    reward -= 1.0

        elif action.action_type.name in (
            "MOVE_LEFT",
            "MOVE_RIGHT"
        ):

            # Exploration/processivity reward
            reward += 0.1

        elif action.action_type.name == "DO_NOTHING":

            # Waiting is acceptable in stable regions
            if (
                before_state["stress"] < 1e-3
                and
                before_state["strain"] < 1e-3
            ):

                reward += 0.5

            else:

                reward -= 0.25

        # ======================================================
        # Local state improvement
        # ======================================================

        crosslink_change = (
            after_state["crosslinks"]
            -
            before_state["crosslinks"]
        )

        reward += 2.0 * crosslink_change

        # ======================================================
        # Penalize excessive local deformation
        # ======================================================

        reward -= 0.01 * abs(
            after_state["stress"]
        )

        reward -= 0.01 * abs(
            after_state["strain"]
        )

        self.total_reward += reward

        return reward

    # ==========================================================
    # One agent step
    # ==========================================================

    def step(self):

        state = self.observe()

        action = self.decide()

        next_state, _, _, info = self.execute(
            action
        )

        reward = self.calculate_reward()

        self.memory.remember(
            state,
            action,
            reward,
            next_state,
            False
        )

        self.action_count += 1

        self.history.append({

            "step":
                self.environment.wall.iteration,

            "agent":
                self.agent_id,

            "enzyme":
                self.enzyme.enzyme_id,

            "action":
                action.action_type.name,

            "reward":
                reward,

            "crosslinks":
                self.environment.wall.num_crosslinks,

            "radius":
                self.environment.wall.average_radius,

            "length":
                self.environment.wall.current_length

        })

        return action, reward, info

    # ==========================================================
    # Reset
    # ==========================================================

    def reset(self):

        self.memory = AgentMemory()

        self.total_reward = 0.0

        self.action_count = 0

        self.history = []

    def register_action_result(
        self,
        action,
        success
    ):

        if hasattr(
            self.planner,
            "register_result"
        ):

            self.planner.register_result(
                action,
                success
            )
    # ==========================================================
    # Diagnostics
    # ==========================================================

    def statistics(self):

        return {

            "agent_id":
                self.agent_id,

            "enzyme_id":
                self.enzyme.enzyme_id,

            "total_reward":
                self.total_reward,

            "actions":
                self.action_count,

            "memory_entries":
                len(self.memory.replay)

        }

    # ==========================================================

    def __repr__(self):

        return (

            f"RemodelingAgent("
            f"id={self.agent_id}, "
            f"enzyme={self.enzyme.enzyme_id})"

        )