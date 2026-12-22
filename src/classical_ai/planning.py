"""STRIPS planning by forward search, with heuristics read off the relaxed problem.

    python -m classical_ai.planning
"""

from dataclasses import dataclass
from itertools import permutations

from .search import a_star


@dataclass(frozen=True)
class Action:
    name: str
    pre: frozenset
    add: frozenset
    delete: frozenset


class Problem:
    def __init__(self, init, goal, actions):
        self.init, self.goal, self.actions = frozenset(init), frozenset(goal), actions

    def applicable(self, state):
        return [a for a in self.actions if a.pre <= state]

    def successors(self, state):
        for a in self.applicable(state):
            yield (state - a.delete) | a.add

    def relaxed_costs(self, state, combine):
        """Cost of each fact if nothing were ever deleted, iterated to a fixed point."""
        cost = dict.fromkeys(state, 0)
        changed = True
        while changed:
            changed = False
            for a in self.actions:
                if all(p in cost for p in a.pre):
                    c = 1 + combine((cost[p] for p in a.pre), default=0)
                    for fact in a.add:
                        if c < cost.get(fact, float("inf")):
                            cost[fact] = c
                            changed = True
        return cost

    def heuristic(self, combine):
        def h(state):
            cost = self.relaxed_costs(state, combine)
            return combine((cost.get(g, float("inf")) for g in self.goal), default=0)
        return h

    def solve(self, heuristic="max"):
        """Return (list of action names or None, states expanded).

        "max" is admissible, so plans are shortest. "add" assumes subgoals are
        independent: usually far fewer states, but no guarantee.
        """
        h = {"none": lambda s: 0, "max": self.heuristic(max),
             "add": self.heuristic(_sum)}[heuristic]
        if h(self.init) == float("inf"):
            return None, 0
        result = a_star(self.init, lambda s: self.goal <= s, self.successors, h)
        if result.path is None:
            return None, result.expanded
        plan = [next(a.name for a in self.applicable(s) if (s - a.delete) | a.add == t)
                for s, t in zip(result.path, result.path[1:])]
        return plan, result.expanded


def _sum(values, default=0):
    return sum(values, default)


def _action(name, pre, add, delete):
    return Action(name, frozenset(pre), frozenset(add), frozenset(delete))


def blocks_world(start, goal):
    """`start` and `goal` are lists of towers, each written bottom to top, such as ["ab", "c"]."""
    blocks = sorted("".join(start))
    if blocks != sorted("".join(goal)):
        raise ValueError("start and goal must use the same blocks")

    def facts(towers):
        out = set()
        for tower in towers:
            out.add(f"on {tower[0]} table")
            out.update(f"on {b} {a}" for a, b in zip(tower, tower[1:]))
            out.add(f"clear {tower[-1]}")
        return out

    actions = []
    for b in blocks:
        for x in blocks:
            if x == b:
                continue
            actions.append(_action(f"move {b} from {x} to table", [f"on {b} {x}", f"clear {b}"],
                                   [f"on {b} table", f"clear {x}"], [f"on {b} {x}"]))
            actions.append(_action(f"move {b} from table to {x}",
                                   [f"on {b} table", f"clear {b}", f"clear {x}"],
                                   [f"on {b} {x}"], [f"on {b} table", f"clear {x}"]))
    for b, x, y in permutations(blocks, 3):
        actions.append(_action(f"move {b} from {x} to {y}",
                               [f"on {b} {x}", f"clear {b}", f"clear {y}"],
                               [f"on {b} {y}", f"clear {x}"], [f"on {b} {x}", f"clear {y}"]))
    return Problem(facts(start), facts(goal), actions)


def delivery(roads, truck, packages, goals):
    """One truck. `roads` lists connected pairs; `packages` and `goals` map package to place."""
    places = sorted({p for road in roads for p in road})
    actions = [_action(f"drive {a} to {b}", [f"truck {a}"], [f"truck {b}"], [f"truck {a}"])
               for road in roads for a, b in (road, road[::-1])]
    for p in packages:
        for place in places:
            actions.append(_action(f"load {p} at {place}", [f"truck {place}", f"{p} at {place}"],
                                   [f"{p} in truck"], [f"{p} at {place}"]))
            actions.append(_action(f"unload {p} at {place}", [f"truck {place}", f"{p} in truck"],
                                   [f"{p} at {place}"], [f"{p} in truck"]))
    init = {f"truck {truck}"} | {f"{p} at {x}" for p, x in packages.items()}
    return Problem(init, {f"{p} at {x}" for p, x in goals.items()}, actions)


def main():
    problems = {
        "blocks: towers bac and ed to edcba": blocks_world(["bac", "ed"], ["edcba"]),
        "delivery": delivery(
            [("depot", "mall"), ("mall", "campus"), ("campus", "port"), ("depot", "port")],
            "depot", {"books": "mall", "parts": "port", "mail": "depot"},
            {"books": "campus", "parts": "depot", "mail": "campus"}),
    }
    for name, problem in problems.items():
        print(name)
        for h in ("none", "max", "add"):
            plan, expanded = problem.solve(h)
            print(f"  h={h:4} {len(plan)} steps, {expanded} states expanded")
        print("   ", "; ".join(problem.solve("max")[0]))


if __name__ == "__main__":
    main()
