"""
Logger for Naviclar-AI.

Stores every interaction performed by the AI.

Author: Anurag Vashisht
"""

from pathlib import Path
import csv


class AgentLogger:

    def __init__(self, filename="outputs/agent_log.csv"):

        self.filename = Path(filename)

        self.filename.parent.mkdir(parents=True, exist_ok=True)

        with open(self.filename, "w", newline="") as f:

            writer = csv.writer(f)

            writer.writerow([
                "step",
                "action",
                "enzyme",
                "reward",
                "crosslinks",
                "radius",
                "length"
            ])

    def log(self, step, action, reward, wall):

        # print(f"LOGGING STEP {step}")

        with open(self.filename, "a", newline="") as f:

            writer = csv.writer(f)

            writer.writerow([
                step,
                action.action_type.name,
                action.enzyme_id,
                reward,
                wall.num_crosslinks,
                wall.average_radius,
                wall.current_length
            ])