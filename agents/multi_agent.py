"""
agents/multi_agent.py

Multi-agent controller for Naviclar-AI.

Coordinates three autonomous remodeling agents
operating on one shared cell-wall environment.
"""

from __future__ import annotations

import csv
from pathlib import Path

from agents.environment import SimulationEnvironment
from agents.remodeling_agent import RemodelingAgent


class MultiAgentController:

    def __init__(
        self,
        environment,
        planner_name="bio",
        reward_name="default"
    ):

        self.environment = environment

        self.agents = []

        self.history = []

        self._create_agents(
            planner_name,
            reward_name
        )

    # ==========================================================
    # Create Agents
    # ==========================================================

    def _create_agents(
        self,
        planner_name,
        reward_name
    ):

        wall = self.environment.wall

        for agent_id, enzyme in enumerate(
            wall.remodelers
        ):

            agent = RemodelingAgent(

                agent_id=agent_id,

                enzyme=enzyme,

                environment=self.environment,

                planner_name=planner_name,

                reward_name=reward_name

            )

            self.agents.append(agent)

    # ==========================================================
    # One Multi-Agent Timestep
    # ==========================================================

    def step(self):

        step_actions = []

        # ======================================================
        # PHASE 1 — OBSERVE + DECIDE
        # ======================================================

        for agent in self.agents:

            state = agent.observe()

            action = agent.decide()

            step_actions.append(
                {
                    "agent": agent,
                    "state": state,
                    "action": action,
                    "success": None
                }
            )

        # ======================================================
        # PHASE 2 — EXECUTE ALL ACTIONS
        # ======================================================

        for item in step_actions:

            action = item["action"]

            success = self.environment.apply_action(
                action
            )

            agent.register_action_result(
                action,
                success
            )

            item["success"] = success

        # ======================================================
        # PHASE 3 — SHARED PHYSICS
        # ======================================================

        self.environment.wall.step(

            dt=self.environment.config.dt,

            integrator=self.environment.integrator,

            damping=self.environment.config.damping,

            apply_remodeling=False

        )

        # ======================================================
        # PHASE 4 — OBSERVE + REWARD + MEMORY
        # ======================================================

        for item in step_actions:

            agent = item["agent"]

            state = item["state"]

            action = item["action"]

            success = item["success"]

            # Observe state AFTER action + physics
            next_state = agent.observe()

            # --------------------------------------------------
            # IMPORTANT:
            # Your current RemodelingAgent.calculate_reward()
            # expects these four arguments.
            # --------------------------------------------------

            reward = agent.calculate_reward(

                action=action,

                before_state=state,

                after_state=next_state,

                action_success=success

            )

            # --------------------------------------------------
            # Store transition
            # --------------------------------------------------

            agent.memory.remember(

                state,

                action,

                reward,

                next_state,

                False

            )

            agent.action_count += 1

            # --------------------------------------------------
            # Log
            # --------------------------------------------------

            record = {

                "step":
                    self.environment.wall.iteration,

                "agent":
                    agent.agent_id,

                "enzyme":
                    agent.enzyme.enzyme_id,

                "action":
                    action.action_type.name,

                "success":
                    success,

                "reward":
                    reward,

                "crosslinks":
                    self.environment.wall.num_crosslinks,

                "radius":
                    self.environment.wall.average_radius,

                "length":
                    self.environment.wall.current_length

            }

            agent.history.append(record)

            self.history.append(record)

        return self.environment.wall.statistics()

    # ==========================================================
    # Run Simulation
    # ==========================================================

    def run(self, steps=None):

        if steps is None:

            steps = self.environment.config.total_steps

        for step in range(steps):

            self.step()

            if step % 100 == 0:

                stats = (
                    self.environment.wall.statistics()
                )

                print(

                    f"Step {step:5d}"

                    f" | Radius "
                    f"{stats['average_radius']:.3f}"

                    f" | Length "
                    f"{stats['length']:.3f}"

                    f" | Crosslinks "
                    f"{stats['num_crosslinks']}"

                )

        return self.history

    # ==========================================================
    # Export Agent Log
    # ==========================================================

    def save_log(
        self,
        filename="outputs/multi_agent_log.csv"
    ):

        path = Path(filename)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not self.history:

            print("No agent history to save.")

            return

        with open(
            path,
            "w",
            newline=""
        ) as f:

            writer = csv.DictWriter(

                f,

                fieldnames=[
                    "step",
                    "agent",
                    "enzyme",
                    "action",
                    "success",
                    "reward",
                    "crosslinks",
                    "radius",
                    "length"
                ]

            )

            writer.writeheader()

            writer.writerows(
                self.history
            )

        print(
            f"Multi-agent log saved to: {path}"
        )

    # ==========================================================
    # Statistics
    # ==========================================================

    def statistics(self):

        return {

            "agents":
                len(self.agents),

            "steps":
                self.environment.wall.iteration,

            "wall_crosslinks":
                self.environment.wall.num_crosslinks,

            "wall_radius":
                self.environment.wall.average_radius,

            "wall_length":
                self.environment.wall.current_length,

            "agent_statistics":
                [
                    agent.statistics()
                    for agent in self.agents
                ]

        }

    # ==========================================================

    def __repr__(self):

        return (

            f"MultiAgentController("
            f"agents={len(self.agents)}, "
            f"step={self.environment.wall.iteration})"

        )