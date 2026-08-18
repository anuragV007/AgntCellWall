"""
run_agent.py

Main entry point for the Naviclar-AI
three-agent remodeling experiment.
"""

from agents.environment import SimulationEnvironment
from agents.multi_agent import MultiAgentController
from simulation.config import CONFIG


def main():

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    CONFIG.number_of_enzymes = 3

    CONFIG.total_steps = 1000

    CONFIG.save_gif = False

    CONFIG.save_mp4 = False

    # ---------------------------------------------------------
    # Environment
    # ---------------------------------------------------------

    environment = SimulationEnvironment(
        config=CONFIG
    )

    # ---------------------------------------------------------
    # Multi-Agent Controller
    # ---------------------------------------------------------

    controller = MultiAgentController(

        environment=environment,

        planner_name="bio",

        reward_name="default"

    )

    print()
    print("=" * 60)
    print("NAVICLAR-AI")
    print("Three-Agent Autonomous Remodeling")
    print("=" * 60)
    print()

    print(controller)

    print()

    for agent in controller.agents:

        print(
            f"Agent {agent.agent_id}"
            f" → Enzyme {agent.enzyme.enzyme_id}"
            f" → Strand {agent.enzyme.strand_index}"
            f" → Bead {agent.enzyme.bead_index}"
        )

    print()

    # ---------------------------------------------------------
    # Run
    # ---------------------------------------------------------

    controller.run()

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    controller.save_log()

    print()

    print("=" * 60)
    print("FINAL STATISTICS")
    print("=" * 60)

    print(
        controller.statistics()
    )


if __name__ == "__main__":

    main()