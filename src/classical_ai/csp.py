"""A general constraint solver, with Sudoku and map coloring as clients.

    python -m classical_ai.csp
"""

from collections import deque


class CSP:
    """Binary constraints only. `constraints[x][y]` is a predicate on (x value, y value)."""

    def __init__(self, domains):
        self.domains = {v: set(d) for v, d in domains.items()}
        self.constraints = {v: {} for v in domains}

    def add(self, x, y, allowed):
        self.constraints[x][y] = allowed
        self.constraints[y][x] = lambda b, a: allowed(a, b)

    def all_different(self, variables):
        variables = list(variables)
        for i, x in enumerate(variables):
            for y in variables[i + 1:]:
                self.add(x, y, lambda a, b: a != b)


class Solver:
    """Backtracking. `propagate` runs AC-3 after each choice, `mrv` picks the tightest variable."""

    def __init__(self, csp, propagate=True, mrv=True):
        self.csp = csp
        self.propagate = propagate
        self.mrv = mrv
        self.assignments = 0

    def ac3(self, domains, arcs=None):
        """Drop values with no support. Changes `domains`; False if one becomes empty."""
        cons = self.csp.constraints
        queue = deque(arcs if arcs is not None else [(x, y) for x in cons for y in cons[x]])
        while queue:
            x, y = queue.popleft()
            ok = cons[x][y]
            keep = {a for a in domains[x] if any(ok(a, b) for b in domains[y])}
            if len(keep) < len(domains[x]):
                if not keep:
                    return False
                domains[x] = keep
                queue.extend((z, x) for z in cons[x] if z != y)
        return True

    def solve(self):
        """Return {variable: value}, or None if there is no solution."""
        domains = dict(self.csp.domains)
        if self.propagate and not self.ac3(domains):
            return None
        return self._extend({}, domains)

    def _extend(self, assigned, domains):
        if len(assigned) == len(domains):
            return assigned
        free = [v for v in domains if v not in assigned]
        cons = self.csp.constraints
        var = min(free, key=lambda v: (len(domains[v]), -len(cons[v]))) if self.mrv else free[0]
        for value in sorted(domains[var]):
            if not all(ok(value, assigned[y]) for y, ok in cons[var].items() if y in assigned):
                continue
            self.assignments += 1
            narrowed = {**domains, var: {value}}
            if self.propagate and not self.ac3(narrowed, [(y, var) for y in cons[var]]):
                continue
            found = self._extend({**assigned, var: value}, narrowed)
            if found is not None:
                return found
        return None


def sudoku(grid):
    """Build the CSP for an 81-character puzzle. `.` or `0` marks a blank."""
    if len(grid) != 81:
        raise ValueError("a Sudoku grid needs 81 characters")
    cells = [(r, c) for r in range(9) for c in range(9)]
    csp = CSP({cell: {int(ch)} if ch in "123456789" else set(range(1, 10))
               for cell, ch in zip(cells, grid)})
    for k in range(9):
        csp.all_different((k, c) for c in range(9))
        csp.all_different((r, k) for r in range(9))
        csp.all_different((k // 3 * 3 + i, k % 3 * 3 + j) for i in range(3) for j in range(3))
    return csp


SOUTH_AMERICA = """Argentina: Bolivia Brazil Chile Paraguay Uruguay
Bolivia: Brazil Chile Paraguay Peru
Brazil: Colombia French-Guiana Guyana Paraguay Peru Suriname Uruguay Venezuela
Chile: Peru
Colombia: Ecuador Peru Venezuela
Ecuador: Peru
French-Guiana: Suriname
Guyana: Suriname Venezuela"""


def map_coloring(borders, colors):
    pairs = [(a.strip(), b) for line in borders.splitlines()
             for a, bs in [line.split(":")] for b in bs.split()]
    csp = CSP({country: set(colors) for pair in pairs for country in pair})
    for a, b in pairs:
        csp.add(a, b, lambda x, y: x != y)
    return csp


PUZZLES = {
    "easy": "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79",
    "hard": "4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......",
}


def main():
    for name, grid in PUZZLES.items():
        solver = Solver(sudoku(grid))
        answer = solver.solve()
        print(f"{name} Sudoku, {solver.assignments} assignments tried")
        for r in range(9):
            print(" ", *(answer[r, c] for c in range(9)))
    for n in (3, 4):
        colors = ["red", "green", "blue", "yellow"][:n]
        answer = Solver(map_coloring(SOUTH_AMERICA, colors)).solve()
        print(f"South America with {n} colors:", answer or "impossible")


if __name__ == "__main__":
    main()
