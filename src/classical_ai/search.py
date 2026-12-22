"""State-space search, applied to the Rush Hour sliding-car puzzle.

    python -m classical_ai.search
"""

import heapq
import time
from collections import deque
from itertools import count


class Result:
    def __init__(self, path, expanded):
        self.path = path
        self.expanded = expanded

    @property
    def cost(self):
        return None if self.path is None else len(self.path) - 1


def _trace(parent, state):
    path = [state]
    while parent[state] is not None:
        state = parent[state]
        path.append(state)
    return path[::-1]


def breadth_first(start, is_goal, successors):
    parent, queue, expanded = {start: None}, deque([start]), 0
    while queue:
        state = queue.popleft()
        if is_goal(state):
            return Result(_trace(parent, state), expanded)
        expanded += 1
        for nxt in successors(state):
            if nxt not in parent:
                parent[nxt] = state
                queue.append(nxt)
    return Result(None, expanded)


def a_star(start, is_goal, successors, h, weight=1):
    """A* with unit step costs. weight > 1 trades optimality for speed."""
    parent, g, closed, expanded = {start: None}, {start: 0}, set(), 0
    tie = count()
    heap = [(weight * h(start), next(tie), start)]
    while heap:
        _, _, state = heapq.heappop(heap)
        if state in closed:
            continue
        if is_goal(state):
            return Result(_trace(parent, state), expanded)
        closed.add(state)
        expanded += 1
        for nxt in successors(state):
            cost = g[state] + 1
            if cost < g.get(nxt, float("inf")):
                g[nxt], parent[nxt] = cost, state
                closed.discard(nxt)
                heapq.heappush(heap, (cost + weight * h(nxt), next(tie), nxt))
    return Result(None, expanded)


def iterative_deepening(start, is_goal, successors, limit=50):
    """Memory use grows with depth only, at the price of repeated work."""
    expanded = 0

    def dive(path, on_path, depth):
        nonlocal expanded
        if is_goal(path[-1]):
            return True
        if depth == 0:
            return False
        expanded += 1
        for nxt in successors(path[-1]):
            if nxt not in on_path:
                path.append(nxt)
                on_path.add(nxt)
                if dive(path, on_path, depth - 1):
                    return True
                on_path.discard(path.pop())
        return False

    for depth in range(limit + 1):
        path = [start]
        if dive(path, {start}, depth):
            return Result(path, expanded)
    return Result(None, expanded)


class RushHour:
    """Slide cars until X reaches the right edge. One move slides one car any distance.

    A state is a tuple with each car's coordinate along its own axis. Everything
    else about a car never changes, so it lives in `self.cars`.
    """

    SIZE = 6

    def __init__(self, board):
        rows = board.split()
        if len(rows) != self.SIZE or any(len(r) != self.SIZE for r in rows):
            raise ValueError("board must be 6 rows of 6 characters")
        cells = {}
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch != ".":
                    cells.setdefault(ch, []).append((r, c))
        self.names = sorted(cells)
        self.cars, start = [], []
        for name in self.names:
            (r, c), (r2, _) = cells[name][0], cells[name][-1]
            horizontal = r == r2
            self.cars.append((horizontal, r if horizontal else c, len(cells[name])))
            start.append(c if horizontal else r)
        self.start = tuple(start)
        self.red = self.names.index("X")

    def _cells(self, i, pos):
        horizontal, line, length = self.cars[i]
        return [(line, pos + k) if horizontal else (pos + k, line) for k in range(length)]

    def occupied(self, state):
        return {cell: i for i, pos in enumerate(state) for cell in self._cells(i, pos)}

    def is_goal(self, state):
        return state[self.red] + self.cars[self.red][2] == self.SIZE

    def successors(self, state):
        taken = self.occupied(state)
        for i, pos in enumerate(state):
            horizontal, line, length = self.cars[i]
            for step in (-1, 1):
                new = pos + step
                while 0 <= new <= self.SIZE - length:
                    front = new if step < 0 else new + length - 1
                    if ((line, front) if horizontal else (front, line)) in taken:
                        break
                    yield state[:i] + (new,) + state[i + 1:]
                    new += step

    def _blockers(self, state, taken):
        row, end = self.cars[self.red][1], state[self.red] + self.cars[self.red][2]
        return {taken[row, c] for c in range(end, self.SIZE) if (row, c) in taken}

    def h_blocking(self, state):
        """Each car in front of X must move at least once, then X itself."""
        return 0 if self.is_goal(state) else 1 + len(self._blockers(state, self.occupied(state)))

    def h_two_level(self, state):
        """Also count one extra move when some blocker is itself hemmed in.

        Only one extra is added in total, since a single car could be what
        hems in several blockers. That keeps the estimate admissible.
        """
        if self.is_goal(state):
            return 0
        taken = self.occupied(state)
        blockers = self._blockers(state, taken)
        row = self.cars[self.red][1]
        stuck = any(not self._can_clear(i, state[i], row, taken) for i in blockers)
        return 1 + len(blockers) + stuck

    def _can_clear(self, i, pos, row, taken):
        _, _, length = self.cars[i]
        for step in (-1, 1):
            new = pos + step
            while 0 <= new <= self.SIZE - length:
                cells = self._cells(i, new)
                if any(taken.get(cell, i) != i for cell in cells):
                    break
                if all(r != row for r, _ in cells):
                    return True
                new += step
        return False

    def render(self, state):
        grid = [["."] * self.SIZE for _ in range(self.SIZE)]
        for (r, c), i in self.occupied(state).items():
            grid[r][c] = self.names[i]
        return "\n".join("".join(row) for row in grid)


PUZZLES = {
    "easy": "AA...O P..Q.O PXXQ.O P..Q.. B...CC B.RRR.",
    "hard": "OAAP.. O..P.. OXXP.. ..BQQQ ..B..E RRR..E",
}


def main():
    for name, board in PUZZLES.items():
        game = RushHour(board)
        problem = game.start, game.is_goal, game.successors
        print(f"\n{name}\n{game.render(game.start)}")
        runs = [("breadth-first", lambda: breadth_first(*problem)),
                ("A*, blocking cars", lambda: a_star(*problem, game.h_blocking)),
                ("A*, two-level", lambda: a_star(*problem, game.h_two_level)),
                ("weighted A*, w=3", lambda: a_star(*problem, game.h_two_level, 3))]
        for label, solve in runs:
            t = time.perf_counter()
            r = solve()
            print(f"  {label:18} {r.cost} moves, {r.expanded:5} states expanded, "
                  f"{(time.perf_counter() - t) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
