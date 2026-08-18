"""
agents/decision_agent.py

Decision agent for Naviclar-AI.

Coordinates interaction between

    • Environment
    • Planner
    • Memory
    • Reward

This is the central AI controller.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from simulation.config import CONFIG
from agents.environment import SimulationEnvironment
from agents.memory import AgentMemory
from agents.planner import build_planner
from agents.reward import build_reward
from agents.logger import AgentLogger


class DecisionAgent:
    """
    High-level autonomous agent.

    Responsibilities

        Observe

            ↓

        Plan

            ↓

        Execute

            ↓

        Learn (store memory)

            ↓

        Repeat
    """

    def __init__(

    self,

    planner_name="random",

    reward_name="default",

    config=CONFIG

    ):

        self.reward_function = build_reward(
            reward_name
        )

        self.environment = SimulationEnvironment(
            config=config,
            reward_function=self.reward_function
        )

        self.planner = build_planner(
            planner_name
        )

        self.memory = AgentMemory()

        self.total_reward = 0.0

        self.episode = 0

        self.logger = AgentLogger()

    # =======================================================
    # Observation
    # =======================================================

    def observe(self):

        return self.environment.get_state()

    # =======================================================
    # Planning
    # =======================================================

    def choose_action(self):

        return self.planner.plan(
            self.environment
        )

    # =======================================================
    # One interaction step
    # =======================================================

    def step(self):

        state = self.observe()

        action = self.choose_action()
        # print(action)

        next_state, reward, done, info = (

            self.environment.step(action)

        )

        self.logger.log(
            self.environment.wall.iteration,
            action,
            reward,
            self.environment.wall
        )


        self.memory.remember(

            state,

            action,

            reward,

            next_state,

            done

        )

        self.total_reward += reward

        return reward, done, info

    # =======================================================
    # Episode
    # =======================================================

    def run_episode(self):

        self.environment.reset()

        self.memory.new_episode()

        self.total_reward = 0.0

        done = False

        while not done:

            reward, done, info = self.step()

        self.episode += 1

        return {

            "episode": self.episode,

            "reward": self.total_reward,

            "steps": info["iteration"]

        }

    # =======================================================
    # Multiple Episodes
    # =======================================================

    def train(self, episodes=1):

        history = []

        for _ in range(episodes):

            result = self.run_episode()

            history.append(result)

            print(

                f"Episode {result['episode']:3d}"

                f" | Reward {result['reward']:.2f}"

                f" | Steps {result['steps']}"

            )

        return history

    # =======================================================
    # Diagnostics
    # =======================================================

    def statistics(self):

        return {

            "episodes": self.episode,

            "total_reward": self.total_reward,

            "memory_entries": len(

                self.memory.replay

            )

        }

    # =======================================================

    def reset(self):

        self.environment.reset()

        self.memory = AgentMemory()

        self.total_reward = 0.0

    # =======================================================

    def __repr__(self):

        return (

            "DecisionAgent("

            f"episodes={self.episode}, "

            f"reward={self.total_reward:.2f})"

        )


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    agent = DecisionAgent(

        planner_name="random",

        reward_name="default"

    )

    print()

    print(agent)

    print()

    results = agent.train(

        episodes=2

    )

    print()

    print(results)

    print()

    print(

        agent.statistics()

    )