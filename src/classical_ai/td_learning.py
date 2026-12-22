"""An agent that learns tic-tac-toe from self-play, graded against perfect play.

    python -m classical_ai.td_learning
"""

import random
from functools import lru_cache

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
EMPTY = "." * 9


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def moves(board):
    return [i for i, ch in enumerate(board) if ch == "."]


def place(board, i, mark):
    return board[:i] + mark + board[i + 1:]


def is_over(board):
    return winner(board) is not None or "." not in board


@lru_cache(None)
def minimax(board, mark):
    """Value for the player about to move: 1 win, 0 draw, -1 loss."""
    if winner(board):
        return -1
    if "." not in board:
        return 0
    other = "O" if mark == "X" else "X"
    return max(-minimax(place(board, i, mark), other) for i in moves(board))


class TDAgent:
    """Learns the value of the positions it leaves behind, from X's point of view."""

    def __init__(self, alpha=0.2, epsilon=0.1, seed=0):
        self.values = {}
        self.alpha = alpha
        self.epsilon = epsilon
        self.rng = random.Random(seed)

    def value(self, board):
        if is_over(board):
            return {"X": 1.0, "O": -1.0, None: 0.0}[winner(board)]
        return self.values.get(board, 0.0)

    def choose(self, board, mark):
        sign = 1 if mark == "X" else -1
        options = [place(board, i, mark) for i in moves(board)]
        self.rng.shuffle(options)
        return max(options, key=lambda b: sign * self.value(b))

    def train(self, games):
        for _ in range(games):
            board, mark = EMPTY, "X"
            while not is_over(board):
                explore = self.rng.random() < self.epsilon
                if explore:
                    nxt = place(board, self.rng.choice(moves(board)), mark)
                else:
                    nxt = self.choose(board, mark)
                    # Exploratory moves are skipped: they say nothing about good play.
                    old = self.values.get(board, 0.0)
                    self.values[board] = old + self.alpha * (self.value(nxt) - old)
                board, mark = nxt, "O" if mark == "X" else "X"
        return self


def play(x_player, o_player):
    board, mark = EMPTY, "X"
    while not is_over(board):
        board = (x_player if mark == "X" else o_player)(board, mark)
        mark = "O" if mark == "X" else "X"
    return winner(board)


def random_player(rng):
    return lambda board, mark: place(board, rng.choice(moves(board)), mark)


def perfect_player(rng):
    def choose(board, mark):
        other = "O" if mark == "X" else "X"
        options = [place(board, i, mark) for i in moves(board)]
        best = max(-minimax(b, other) for b in options)
        return rng.choice([b for b in options if -minimax(b, other) == best])
    return choose


def record(agent, make_opponent, games=1000, seed=1):
    """Wins, draws and losses for the agent, alternating who starts."""
    opponent = make_opponent(random.Random(seed))
    tally = [0, 0, 0]
    for g in range(games):
        mine = "X" if g % 2 == 0 else "O"
        won = play(agent.choose, opponent) if mine == "X" else play(opponent, agent.choose)
        tally[1 if won is None else 0 if won == mine else 2] += 1
    return tuple(tally)


def main():
    print("self-play games   vs random (W/D/L)    vs perfect (W/D/L)")
    agent, done = TDAgent(), 0
    for target in (0, 1000, 5000, 20000, 50000):
        agent.train(target - done)
        done = target
        a, b = record(agent, random_player), record(agent, perfect_player)
        print(f"{target:15}   {'/'.join(map(str, a)):18}   {'/'.join(map(str, b))}")


if __name__ == "__main__":
    main()
