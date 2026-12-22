"""Vacuum-cleaning agents with increasing amounts of memory.

    python -m classical_ai.agents
"""

import random
from collections import deque

MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


class Room:
    """A walled grid. The agent senses dirt under it and whether its last move hit something."""

    def __init__(self, size=8, dirt=0.3, obstacles=0.15, seed=0):
        rng = random.Random(seed)
        cells = [(r, c) for r in range(size) for c in range(size)]
        self.position = (0, 0)
        self.blocked = {c for c in cells if c != (0, 0) and rng.random() < obstacles}
        self.floor = self._reachable(set(cells) - self.blocked)
        self.dirty = {c for c in sorted(self.floor) if rng.random() < dirt}
        self.bumped = False

    def _reachable(self, free):
        seen, queue = {self.position}, deque([self.position])
        while queue:
            r, c = queue.popleft()
            for dr, dc in MOVES.values():
                n = r + dr, c + dc
                if n in free and n not in seen:
                    seen.add(n)
                    queue.append(n)
        return seen

    def percept(self):
        return self.position in self.dirty, self.bumped

    def act(self, action):
        self.bumped = False
        if action == "suck":
            self.dirty.discard(self.position)
        elif action in MOVES:
            dr, dc = MOVES[action]
            target = self.position[0] + dr, self.position[1] + dc
            if target in self.floor:
                self.position = target
            else:
                self.bumped = True


class ReflexAgent:
    """Reacts to the current percept only, so all it can do is wander."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def __call__(self, percept):
        dirty, _ = percept
        return "suck" if dirty else self.rng.choice(list(MOVES))


class ModelBasedAgent:
    """Tracks its own position and a map, and heads for the nearest unvisited cell.

    It stops once nothing reachable is left to visit.
    """

    def __init__(self):
        self.at = (0, 0)
        self.visited = {self.at}
        self.walls = set()
        self.last = None

    def _neighbours(self, cell):
        for name, (dr, dc) in MOVES.items():
            yield name, (cell[0] + dr, cell[1] + dc)

    def __call__(self, percept):
        dirty, bumped = percept
        if self.last is not None:
            if bumped:
                self.walls.add(self.last)
            else:
                self.at = self.last
                self.visited.add(self.at)
            self.last = None
        if dirty:
            return "suck"
        first_step = {self.at: None}
        queue = deque([self.at])
        while queue:
            cell = queue.popleft()
            for name, n in self._neighbours(cell):
                if n in first_step or n in self.walls:
                    continue
                first_step[n] = first_step[cell] or name
                if n not in self.visited:
                    move = first_step[n]
                    self.last = dict(self._neighbours(self.at))[move]
                    return move
                queue.append(n)
        return "stop"


def simulate(agent, room, limit=2000):
    """Run until the floor is clean and the agent stops, or time is up.

    Returns (steps until clean or None, total steps taken).
    """
    clean_at = 0 if not room.dirty else None
    for step in range(1, limit + 1):
        action = agent(room.percept())
        if action == "stop":
            return clean_at, step - 1
        room.act(action)
        if clean_at is None and not room.dirty:
            clean_at = step
    return clean_at, limit


def main():
    rooms = 200
    print(f"{rooms} random 8x8 rooms, 2000 steps at most")
    for name, make in [("reflex", lambda s: ReflexAgent(s)), ("model-based", lambda s: ModelBasedAgent())]:
        runs = [simulate(make(s), Room(seed=s)) for s in range(rooms)]
        done = sorted(c for c, _ in runs if c is not None)
        print(f"{name:12} cleaned {len(done)}/{rooms} rooms, median {done[len(done) // 2]} steps "
              f"to clean, mean {sum(t for _, t in runs) / rooms:.0f} steps before stopping")


if __name__ == "__main__":
    main()
