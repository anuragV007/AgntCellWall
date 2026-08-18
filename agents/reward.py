"""
agents/reward.py

Reward functions for Naviclar-AI.

Different reward strategies can be plugged into the
simulation without modifying the environment.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from abc import ABC, abstractmethod


# ============================================================
# Base Reward
# ============================================================

class RewardFunction(ABC):
    """
    Base class for every reward function.
    """

    @abstractmethod
    def compute(self, wall) -> float:
        pass

    def __call__(self, wall):

        return self.compute(wall)


# ============================================================
# Default Reward
# ============================================================

class DefaultReward(RewardFunction):
    """
    Differential reward.

    Rewards improvements rather than absolute state.

    Encourages:
        • repairing crosslinks
        • controlled elongation
        • stable radius
        • low elastic energy
        • low kinetic energy
    """

    def __init__(self):

        self.prev_crosslinks = None
        self.prev_radius = None
        self.prev_length = None

    def compute(self, wall):

        radius = wall.average_radius
        length = wall.current_length
        crosslinks = wall.num_crosslinks

        # First timestep
        if self.prev_crosslinks is None:

            self.prev_crosslinks = crosslinks
            self.prev_radius = radius
            self.prev_length = length

            return 0.0

        ######################################################
        # Changes since previous step
        ######################################################

        delta_crosslinks = crosslinks - self.prev_crosslinks

        delta_length = length - self.prev_length

        delta_radius = abs(radius - self.prev_radius)

        ######################################################
        # Reward
        ######################################################

        reward = 0.0

        # --------------------------------------------------
        # Reward useful crosslink repair
        # --------------------------------------------------

        reward += 8.0 * delta_crosslinks

        # --------------------------------------------------
        # Penalize abrupt radius changes
        # --------------------------------------------------

        reward -= 20.0 * delta_radius

        # --------------------------------------------------
        # Mechanical stability
        # --------------------------------------------------

        reward -= 0.01 * wall.elastic_energy

        reward -= 0.02 * wall.kinetic_energy

        # --------------------------------------------------
        # Controlled growth
        # --------------------------------------------------

        if 0.0 <= delta_length <= 0.05:

            reward += 1.0

        elif delta_length > 0.05:

            reward -= 2.0

        self.prev_crosslinks = crosslinks

        self.prev_radius = radius

        self.prev_length = length

        return reward

        ######################################################
        # Store current state
        ######################################################

        self.prev_crosslinks = crosslinks
        self.prev_radius = radius
        self.prev_length = length

        return reward

# ============================================================
# Stability Reward
# ============================================================

class StabilityReward(RewardFunction):
    """
    Encourage mechanical stability.
    """

    def compute(self, wall):

        reward = 0.0

        radius_error = abs(

            wall.average_radius -

            wall.radius

        )

        reward -= radius_error

        reward += wall.num_crosslinks * 0.05

        reward -= wall.kinetic_energy * 0.02

        return reward


# ============================================================
# Growth Reward
# ============================================================

class GrowthReward(RewardFunction):
    """
    Encourage expansion while maintaining integrity.
    """

    def compute(self, wall):

        reward = 0.0

        reward += wall.current_length * 0.10

        reward += wall.average_radius * 0.05

        reward += wall.num_crosslinks * 0.03

        reward -= wall.elastic_energy * 0.02

        return reward


# ============================================================
# Exploration Reward
# ============================================================

class ExplorationReward(RewardFunction):
    """
    Temporary reward encouraging the
    agent to explore different actions.

    Placeholder for future work.
    """

    def compute(self, wall):

        return 1.0


# ============================================================
# Reward Factory
# ============================================================

def build_reward(name="default"):

    name = name.lower()

    if name == "default":

        return DefaultReward()

    elif name == "stability":

        return StabilityReward()

    elif name == "growth":

        return GrowthReward()

    elif name == "exploration":

        return ExplorationReward()

    else:

        raise ValueError(

            f"Unknown reward function '{name}'."

        )


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print()

    print("Available Reward Functions")

    print()

    print("• DefaultReward")

    print("• StabilityReward")

    print("• GrowthReward")

    print("• ExplorationReward")