"""Connect Four with alpha-beta search.

    python -m classical_ai.games            play against the program
    python -m classical_ai.games --bench    count positions with and without pruning
"""

import sys

ROWS, COLS = 6, 7
ORDER = (3, 2, 4, 1, 5, 0, 6)  # centre first: strong moves early means more cutoffs
WIN = 1_000_000


def _windows():
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + k * dr, c + k * dc) for k in range(4)]
                if all(0 <= a < ROWS and 0 <= b < COLS for a, b in cells):
                    yield sum(1 << (b * (ROWS + 1) + a) for a, b in cells)


WINDOWS = tuple(_windows())


def has_four(stones):
    # Each column has a spare bit on top, so shifted lines cannot wrap around.
    for shift in (1, ROWS, ROWS + 1, ROWS + 2):
        pairs = stones & (stones >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


class Board:
    """Two bitboards: `mine` belongs to the player to move."""

    __slots__ = ("mine", "theirs", "heights")

    def __init__(self, mine=0, theirs=0, heights=(0,) * COLS):
        self.mine, self.theirs, self.heights = mine, theirs, heights

    @classmethod
    def from_moves(cls, columns):
        board = cls()
        for c in columns:
            board = board.play(c)
        return board

    def moves(self):
        return [c for c in ORDER if self.heights[c] < ROWS]

    def play(self, c):
        if not 0 <= c < COLS or self.heights[c] >= ROWS:
            raise ValueError(f"column {c} is not playable")
        stone = 1 << (c * (ROWS + 1) + self.heights[c])
        heights = self.heights[:c] + (self.heights[c] + 1,) + self.heights[c + 1:]
        return Board(self.theirs, self.mine | stone, heights)

    def lost(self):
        """True if the previous player just connected four."""
        return has_four(self.theirs)

    def evaluate(self):
        """Score open lines: 1 for one stone, 4 for two, 16 for three."""
        score = 0
        for w in WINDOWS:
            a, b = (self.mine & w).bit_count(), (self.theirs & w).bit_count()
            if a and not b:
                score += 4 ** (a - 1)
            elif b and not a:
                score -= 4 ** (b - 1)
        return score

    def render(self):
        even = sum(self.heights) % 2 == 0
        x, o = (self.mine, self.theirs) if even else (self.theirs, self.mine)
        rows = []
        for r in reversed(range(ROWS)):
            bits = [1 << (c * (ROWS + 1) + r) for c in range(COLS)]
            rows.append(" ".join("X" if x & b else "O" if o & b else "." for b in bits))
        return "\n".join(rows + [" ".join(map(str, range(COLS)))])


class Searcher:
    """Negamax. Pruning and the transposition table can be switched off to compare."""

    def __init__(self, prune=True, table=True):
        self.prune = prune
        self.table = {} if table else None
        self.nodes = 0

    def best_move(self, board, depth):
        """Return (column, score) for the player to move."""
        best, best_score = None, -WIN * 2
        for c in board.moves():
            alpha = best_score if self.prune else -WIN * 2
            score = -self._value(board.play(c), depth - 1, -WIN * 2, -alpha)
            if score > best_score:
                best, best_score = c, score
        return best, best_score

    def _value(self, board, depth, alpha, beta):
        self.nodes += 1
        if board.lost():
            return -WIN - depth  # more depth left means a quicker loss, which is worse
        moves = board.moves()
        if not moves:
            return 0
        if depth == 0:
            return board.evaluate()
        key = (board.mine, board.theirs, depth)
        if self.table is not None and key in self.table:
            kind, value = self.table[key]
            if (kind == "exact" or (kind == "lower" and value >= beta)
                    or (kind == "upper" and value <= alpha)):
                return value
        best, a = -WIN * 2, alpha
        for c in moves:
            best = max(best, -self._value(board.play(c), depth - 1, -beta, -a))
            if self.prune:
                a = max(a, best)
                if a >= beta:
                    break
        if self.table is not None:
            kind = "exact"
            if self.prune:
                kind = "lower" if best >= beta else "upper" if best <= alpha else "exact"
            self.table[key] = kind, best
        return best


def bench():
    board = Board.from_moves([3, 3, 2, 4])
    print("depth  minimax  alpha-beta  with table")
    for depth in range(1, 7):
        row = []
        for prune, table in ((False, False), (True, False), (True, True)):
            s = Searcher(prune, table)
            s.best_move(board, depth)
            row.append(s.nodes)
        print(f"{depth:5}  {row[0]:7}  {row[1]:10}  {row[2]:10}")


def play():
    board, human = Board(), True
    while True:
        print("\n" + board.render())
        if board.lost():
            print("You lose." if human else "You win!")
            return
        if not board.moves():
            print("Draw.")
            return
        if human:
            try:
                board = board.play(int(input("column: ")))
            except ValueError:
                print("Pick a column from 0 to 6 that is not full.")
                continue
        else:
            c, _ = Searcher().best_move(board, 6)
            print(f"program plays {c}")
            board = board.play(c)
        human = not human


if __name__ == "__main__":
    bench() if "--bench" in sys.argv else play()
