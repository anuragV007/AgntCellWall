"""
agents/planner.py

Action definitions and planning strategies for Naviclar-AI.

Every AI planner (Random, Rule-based, RL, LLM)
generates Action objects defined here.

Author: Anurag Vashisht
Project: Naviclar-AI
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto

import random
from enum import Enum


# ============================================================
# Action Space
# ============================================================

class ActionType(Enum):

    DO_NOTHING = auto()

    MOVE_LEFT = auto()

    MOVE_RIGHT = auto()

    BREAK_CROSSLINK = auto()

    CREATE_CROSSLINK = auto()


# ============================================================
# Action Object
# ============================================================

@dataclass
class Action:
    """
    One action selected by an AI agent.
    """

    action_type: ActionType

    enzyme_id: int

    metadata: dict | None = None

    def __repr__(self):

        return (
            f"Action("
            f"{self.action_type.name}, "
            f"enzyme={self.enzyme_id})"
        )


# ============================================================
# Planner Base Class
# ============================================================

class Planner(ABC):
    """
    Base class for every planner.
    """

    @abstractmethod
    def plan(
        self,
        environment
    ) -> Action:

        pass


# ============================================================
# Random Planner
# ============================================================

class RandomPlanner(Planner):
    """
    Baseline planner.

    Selects a random enzyme and
    a random action.

    Used for debugging.
    """

    def __init__(self, seed=None):

        self.random = random.Random(seed)

    def plan(self, environment):

        wall = environment.wall

        enzyme = self.random.choice(
            wall.remodelers
        )

        action = self.random.choice(

            [

                ActionType.DO_NOTHING,

                ActionType.MOVE_LEFT,

                ActionType.MOVE_RIGHT,

                ActionType.BREAK_CROSSLINK,

                ActionType.CREATE_CROSSLINK

            ]

        )

        return Action(

            action_type=action,

            enzyme_id=enzyme.enzyme_id

        )


# ============================================================
# Rule Based Planner
# ============================================================

class RuleBasedPlanner(Planner):
    """
    Biologically-inspired heuristic planner.

    Decisions are based only on local
    neighbourhood information.

    Priority

        1. Repair weak regions
        2. Relieve overstressed regions
        3. Explore
    """

    def __init__(self):

        self.random = random.Random()

    def plan(self, environment):

        wall = environment.wall

        # -----------------------------------------
        # Choose one remodeler randomly
        # -----------------------------------------

        enzyme = self.random.choice(
            wall.remodelers
        )

        bead = enzyme.current_bead

        num_crosslinks = len(bead.crosslinks)

        strain = bead.strain

        stress = bead.stress

        # -----------------------------------------
        # Rule 1
        # Repair weak locations
        # -----------------------------------------

        if num_crosslinks == 0:

            return Action(
                ActionType.CREATE_CROSSLINK,
                enzyme.enzyme_id
            )

        # -----------------------------------------
        # Rule 2
        # Too many crosslinks -> relax
        # -----------------------------------------

        if num_crosslinks >= 3:

            return Action(
                ActionType.BREAK_CROSSLINK,
                enzyme.enzyme_id
            )

        # -----------------------------------------
        # Rule 3
        # High strain -> move
        # -----------------------------------------

        if strain > 0.10 or stress > 0.10:

            if self.random.random() < 0.5:

                action = ActionType.MOVE_LEFT

            else:

                action = ActionType.MOVE_RIGHT

            return Action(
                action,
                enzyme.enzyme_id
            )

        # -----------------------------------------
        # Rule 4
        # Exploration
        # -----------------------------------------

        action = self.random.choice(

            [

                ActionType.MOVE_LEFT,

                ActionType.MOVE_RIGHT,

                ActionType.DO_NOTHING

            ]

        )

        return Action(
            action,
            enzyme.enzyme_id
        )

# ============================================================
# Biology Paper Planner
# ============================================================

class BioInspiredPlanner(Planner):
    """
    Utility-based biological planner.

    The planner evaluates only actions that are
    physically/biologically feasible at the enzyme's
    current location.

    Decision process:

        Observe local state
              ↓
        Find feasible actions
              ↓
        Calculate utility
              ↓
        Select highest utility
              ↓
        Execute action
    """

    def __init__(self):

        self.random = random.Random()

        self.previous_direction = ActionType.MOVE_RIGHT

        # --------------------------------------------------
        # Action failure memory
        # --------------------------------------------------

        self.failed_actions = {}

    def register_result(self, action, success):
        """
        Inform the planner whether its previous action
        succeeded or failed.

        Failed actions receive a temporary penalty so that
        the planner does not repeatedly attempt the same
        impossible operation at the same location.
        """

        if action is None:
            return

        key = (
            action.enzyme_id,
            action.action_type
        )

        if success:

            self.failed_actions.pop(
                key,
                None
            )

        else:

            self.failed_actions[key] = (
                self.failed_actions.get(key, 0) + 1
            )

    # ========================================================
    # Candidate Crosslink
    # ========================================================

    def find_create_partner(self, wall, bead, enzyme):
        """
        Find the best bead on another strand that can
        receive a new crosslink.

        Returns
        -------
        PGBead or None
        """

        candidates = []

        for strand in wall.strands:

            # Never connect to the same strand
            if strand.strand_id == enzyme.strand_index:
                continue

            # Find closest bead on this strand
            partner = min(
                strand.beads,
                key=lambda b: bead.distance_to(b)
            )

            # ------------------------------------------------
            # Reject duplicate crosslinks
            # ------------------------------------------------

            already_connected = False

            for link in bead.crosslinks:

                if (
                    link.bead1 is partner
                    or
                    link.bead2 is partner
                ):
                    already_connected = True
                    break

            if already_connected:
                continue

            candidates.append(partner)

        if not candidates:
            return None

        # Closest valid partner
        return min(
            candidates,
            key=lambda b: bead.distance_to(b)
        )

    # ========================================================
    # Feasibility
    # ========================================================

    def can_create(self, environment, enzyme):

        bead = enzyme.current_bead

        partner = self.find_create_partner(
            environment.wall,
            bead,
            enzyme
        )

        return partner is not None

    # ========================================================

    def can_break(self, bead):

        return len(bead.crosslinks) > 1

    # ========================================================
    # Utility Functions
    # ========================================================

    def utility_create(self, bead):

        links = len(bead.crosslinks)

        if links == 0:
            score = 15.0

        elif links == 1:
            score = 8.0

        elif links == 2:
            score = 2.0

        else:
            score = -10.0

        # Local neighbourhood
        if bead.neighbors:

            average_links = sum(
                len(n.crosslinks)
                for n in bead.neighbors
            ) / len(bead.neighbors)

            if average_links < 1.0:
                score += 8.0

            elif average_links < 2.0:
                score += 4.0

            else:
                score -= 3.0

        # Mechanical deformation
        score += min(
            abs(float(bead.strain)) * 5.0,
            5.0
        )

        score += min(
            abs(float(bead.stress)) * 5.0,
            5.0
        )

        return score

    # ========================================================

    def utility_break(self, bead):

        links = len(bead.crosslinks)

        # Never break an already weak location
        if links <= 1:
            return float("-inf")

        if links == 2:
            score = -2.0

        elif links == 3:
            score = 4.0

        else:
            score = 8.0

        score += abs(float(bead.stress)) * 6.0

        return score

    # ========================================================

    def utility_move(self, bead):

        score = 5.0

        score += abs(float(bead.strain)) * 12.0

        score += abs(float(bead.stress)) * 12.0

        # Prefer moving toward weak local regions
        weak_neighbours = sum(
            1
            for n in bead.neighbors
            if len(n.crosslinks) <= 1
        )

        score += weak_neighbours * 2.0

        return score

    # ========================================================

    def utility_wait(self, bead):

        if (
            abs(float(bead.stress)) < 1e-4
            and
            abs(float(bead.strain)) < 1e-4
            and
            len(bead.crosslinks) >= 2
        ):
            return 1.0

        return -5.0

    # ========================================================
    # Planning
    # ========================================================

    def plan_for_enzyme(self, environment, enzyme):

        wall = environment.wall

        bead = enzyme.current_bead

        utilities = {}

        
        # ----------------------------------------------------
        # CREATE
        # ----------------------------------------------------

        if self.can_create(environment, enzyme):

            utilities[
                ActionType.CREATE_CROSSLINK
            ] = self.utility_create(bead)

        # ----------------------------------------------------
        # BREAK
        # ----------------------------------------------------

        if self.can_break(bead):

            utilities[
                ActionType.BREAK_CROSSLINK
            ] = self.utility_break(bead)

        # ----------------------------------------------------
        # MOVE
        # ----------------------------------------------------

        utilities[
            ActionType.MOVE_LEFT
        ] = self.utility_move(bead)

        utilities[
            ActionType.MOVE_RIGHT
        ] = self.utility_move(bead)

        # ----------------------------------------------------
        # WAIT
        # ----------------------------------------------------

        utilities[
            ActionType.DO_NOTHING
        ] = self.utility_wait(bead)

        # --------------------------------------------------
        # Penalize actions that recently failed
        # --------------------------------------------------

        for action_type in utilities:

            key = (
                enzyme.enzyme_id,
                action_type
            )

            failures = self.failed_actions.get(
                key,
                0
            )

            if failures > 0:

                utilities[action_type] -= (
                    5.0 * failures
                )

        # ----------------------------------------------------
        # Select highest utility
        # ----------------------------------------------------

        best_score = max(
            utilities.values()
        )

        best_actions = [
            action
            for action, score in utilities.items()
            if abs(score - best_score) < 1e-9
        ]

        # Random tie-breaking ONLY
        # between genuinely equivalent actions
        best_action = self.random.choice(
            best_actions
        )

        metadata = {
            "utilities": {
                action.name: float(score)
                for action, score in utilities.items()
            }
        }

        # ----------------------------------------------------
        # Attach candidate partner for CREATE
        # ----------------------------------------------------

        if (
            best_action ==
            ActionType.CREATE_CROSSLINK
        ):

            partner = self.find_create_partner(
                wall,
                bead,
                enzyme
            )

            if partner is not None:

                metadata["partner_bead_id"] = (
                    partner.bead_id
                )

                metadata["partner_strand"] = (
                    partner.strand_index
                )

                metadata["partner_bead"] = (
                    partner.bead_index
                )

        return Action(
            action_type=best_action,
            enzyme_id=enzyme.enzyme_id,
            metadata=metadata
        )

    # ========================================================

    def plan(self, environment):

        """
        Backward-compatible single-agent interface.
        """

        best_enzyme = max(
            environment.wall.remodelers,
            key=lambda enzyme: (
                abs(float(enzyme.current_bead.stress))
                +
                abs(float(enzyme.current_bead.strain))
                +
                self.random.random() * 1e-3
            )
        )

        return self.plan_for_enzyme(
            environment,
            best_enzyme
        )

# ============================================================
# Planner Factory
# ============================================================

def build_planner(name="random"):

    name = name.lower()

    if name == "random":

        return RandomPlanner()

    if name == "rule":

        return RuleBasedPlanner()
    
    if name == "bio":

        return BioInspiredPlanner()

    raise ValueError(

        f"Unknown planner '{name}'."

    )


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    planner = RandomPlanner()

    print()

    print("Available Action Types")

    print()

    for action in ActionType:

        print(action)

    print()

    print("Planner module loaded.")