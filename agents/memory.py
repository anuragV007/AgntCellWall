"""
agents/memory.py

Memory module for Naviclar-AI.

Stores the complete interaction history between
an AI agent and the simulation environment.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Any, Dict, List
import copy


# ============================================================
# Memory Entry
# ============================================================

@dataclass
class MemoryEntry:
    """
    One transition in the simulation.

    state
        Observation before action

    action
        Selected action

    reward
        Immediate reward

    next_state
        Observation after action

    done
        Whether the episode terminated
    """

    state: Dict[str, Any]

    action: Any

    reward: float

    next_state: Dict[str, Any]

    done: bool


# ============================================================
# Replay Memory
# ============================================================

class ReplayMemory:
    """
    Replay buffer.

    Compatible with

        • Random planners
        • Rule planners
        • RL algorithms
        • LLM agents
    """

    def __init__(self, capacity: int = 10000):

        self.capacity = capacity

        self.buffer = deque(maxlen=capacity)

    # --------------------------------------------------------

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        transition = MemoryEntry(

            state=copy.deepcopy(state),

            action=copy.deepcopy(action),

            reward=reward,

            next_state=copy.deepcopy(next_state),

            done=done

        )

        self.buffer.append(transition)

    # --------------------------------------------------------

    def clear(self):

        self.buffer.clear()

    # --------------------------------------------------------

    def sample(self, batch_size):

        import random

        batch_size = min(

            batch_size,

            len(self.buffer)

        )

        return random.sample(

            self.buffer,

            batch_size

        )

    # --------------------------------------------------------

    def latest(self):

        if len(self.buffer) == 0:

            return None

        return self.buffer[-1]

    # --------------------------------------------------------

    def first(self):

        if len(self.buffer) == 0:

            return None

        return self.buffer[0]

    # --------------------------------------------------------

    def all(self):

        return list(self.buffer)

    # --------------------------------------------------------

    def rewards(self):

        return [

            item.reward

            for item in self.buffer

        ]

    # --------------------------------------------------------

    def total_reward(self):

        return sum(

            self.rewards()

        )

    # --------------------------------------------------------

    def average_reward(self):

        if len(self.buffer) == 0:

            return 0.0

        return (

            self.total_reward()

            / len(self.buffer)

        )

    # --------------------------------------------------------

    def statistics(self):

        return {

            "entries": len(self.buffer),

            "capacity": self.capacity,

            "total_reward": self.total_reward(),

            "average_reward": self.average_reward()

        }

    # --------------------------------------------------------

    def export(self):

        """
        Export memory as list of dictionaries.
        """

        output = []

        for transition in self.buffer:

            output.append({

                "state": transition.state,

                "action": str(

                    transition.action

                ),

                "reward": transition.reward,

                "next_state": transition.next_state,

                "done": transition.done

            })

        return output

    # --------------------------------------------------------

    def __len__(self):

        return len(self.buffer)

    # --------------------------------------------------------

    def __iter__(self):

        return iter(self.buffer)

    # --------------------------------------------------------

    def __repr__(self):

        return (

            "ReplayMemory("

            f"{len(self.buffer)}/"

            f"{self.capacity}"

            ")"

        )


# ============================================================
# Agent Memory
# ============================================================

class AgentMemory:
    """
    High-level memory manager.

    Separates

        • short-term memory

        • long-term memory

    Future LLM agents can retrieve
    information from here.
    """

    def __init__(

        self,

        replay_capacity=10000

    ):

        self.replay = ReplayMemory(

            replay_capacity

        )

        self.current_episode = []

    # --------------------------------------------------------

    def remember(

        self,

        state,

        action,

        reward,

        next_state,

        done

    ):

        self.replay.add(

            state,

            action,

            reward,

            next_state,

            done

        )

    # --------------------------------------------------------

    def new_episode(self):

        self.current_episode = []

    # --------------------------------------------------------

    def summary(self):

        return {

            "episodes": len(self.current_episode),

            "replay_entries": len(

                self.replay

            ),

            "average_reward":

                self.replay.average_reward()

        }

    # --------------------------------------------------------

    def __repr__(self):

        return (

            "AgentMemory("

            f"{len(self.replay)} transitions"

            ")"

        )

    def action_history(self):

        return [

            str(entry.action)

            for entry in self.replay

        ]

    def recent_actions(self, n=10):

        history = self.action_history()

        return history[-n:]


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    memory = AgentMemory()

    memory.remember(

        state={"radius": 15},

        action="MOVE_RIGHT",

        reward=1.5,

        next_state={"radius": 15.1},

        done=False

    )

    memory.remember(

        state={"radius": 15.1},

        action="BREAK_CROSSLINK",

        reward=-2,

        next_state={"radius": 15.0},

        done=False

    )

    print()

    print(memory)

    print()

    print(memory.replay.statistics())

    print()

    print(memory.replay.latest())