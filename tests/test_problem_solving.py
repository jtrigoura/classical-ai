import random

import pytest

from classical_ai.agents import ModelBasedAgent, Room, simulate
from classical_ai.csp import PUZZLES as SUDOKU
from classical_ai.csp import SOUTH_AMERICA, Solver, map_coloring, sudoku
from classical_ai.games import Board, Searcher
from classical_ai.planning import blocks_world, delivery
from classical_ai.search import PUZZLES, RushHour, a_star, breadth_first, iterative_deepening


def test_model_based_agent_cleans_every_reachable_cell():
    for seed in range(50):
        room = Room(seed=seed)
        clean_at, _ = simulate(ModelBasedAgent(), room)
        assert clean_at is not None and not room.dirty


@pytest.mark.parametrize("name", PUZZLES)
def test_rush_hour_searches_agree(name):
    game = RushHour(PUZZLES[name])
    problem = game.start, game.is_goal, game.successors
    bfs = breadth_first(*problem)
    assert bfs.cost is not None
    for h in (game.h_blocking, game.h_two_level):
        found = a_star(*problem, h)
        assert found.cost == bfs.cost
        assert found.expanded <= bfs.expanded
    for a, b in zip(bfs.path, bfs.path[1:]):
        assert b in set(game.successors(a))


def test_rush_hour_heuristics_are_admissible():
    game = RushHour(PUZZLES["easy"])
    state, rng = game.start, random.Random(0)
    for _ in range(25):
        state = rng.choice(list(game.successors(state)))
        true = breadth_first(state, game.is_goal, game.successors).cost
        assert game.h_blocking(state) <= game.h_two_level(state) <= true


def test_iterative_deepening_and_unsolvable():
    def step(n):
        return [m for m in (n + 1, n * 2) if m <= 40]

    assert iterative_deepening(1, lambda n: n == 40, step).cost == \
        breadth_first(1, lambda n: n == 40, step).cost
    assert breadth_first(1, lambda n: n == 41, step).path is None


def test_connect_four_win_detection():
    assert Board.from_moves([0, 1, 0, 1, 0, 1, 0]).lost()             # vertical
    assert Board.from_moves([0, 0, 1, 1, 2, 2, 3]).lost()             # horizontal
    assert Board.from_moves([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3]).lost()  # diagonal
    assert not Board.from_moves([0, 1, 0, 1, 0, 1]).lost()
    with pytest.raises(ValueError):
        Board.from_moves([0] * 7)


def test_connect_four_takes_wins_and_blocks():
    assert Searcher().best_move(Board.from_moves([0, 6, 1, 6, 2, 5]), 4)[0] == 3
    assert Searcher().best_move(Board.from_moves([0, 6, 0, 6, 0]), 4)[0] == 0


def test_pruning_never_changes_the_value():
    rng = random.Random(3)
    for _ in range(12):
        board = Board()
        for _ in range(rng.randrange(3, 14)):
            nxt = board.play(rng.choice(board.moves()))
            if nxt.lost():
                break
            board = nxt
        results = {Searcher(p, t).best_move(board, 4) for p, t in
                   ((False, False), (True, False), (True, True))}
        assert len(results) == 1


@pytest.mark.parametrize("name", SUDOKU)
def test_sudoku(name):
    grid = SUDOKU[name]
    answer = Solver(sudoku(grid)).solve()
    full = set(range(1, 10))
    for k in range(9):
        assert {answer[k, c] for c in range(9)} == full
        assert {answer[r, k] for r in range(9)} == full
        assert {answer[k // 3 * 3 + i, k % 3 * 3 + j] for i in range(3) for j in range(3)} == full
    assert all(ch == "." or answer[divmod(i, 9)] == int(ch) for i, ch in enumerate(grid))


def test_csp_reports_no_solution():
    assert Solver(sudoku("11" + "." * 79)).solve() is None
    assert Solver(map_coloring(SOUTH_AMERICA, "ab")).solve() is None


def test_solver_without_heuristics_still_correct():
    csp = map_coloring(SOUTH_AMERICA, "abcd")
    answer = Solver(csp, propagate=False, mrv=False).solve()
    assert all(answer[x] != answer[y] for x in csp.constraints for y in csp.constraints[x])


def run_plan(problem, plan):
    state, by_name = problem.init, {a.name: a for a in problem.actions}
    for name in plan:
        action = by_name[name]
        assert action.pre <= state
        state = (state - action.delete) | action.add
    return state


def test_sussman_anomaly():
    # c sits on a. Solving "a on b" and "b on c" one at a time undoes work.
    problem = blocks_world(["ac", "b"], ["cba"])
    plan, _ = problem.solve("max")
    assert len(plan) == 3
    assert problem.goal <= run_plan(problem, plan)


def test_planning_heuristics():
    problem = delivery([("a", "b"), ("b", "c")], "a", {"p": "c", "q": "a"}, {"p": "a", "q": "c"})
    lengths = {}
    for h in ("none", "max", "add"):
        plan, _ = problem.solve(h)
        assert problem.goal <= run_plan(problem, plan)
        lengths[h] = len(plan)
    assert lengths["none"] == lengths["max"] <= lengths["add"]


def test_unreachable_goal():
    assert delivery([("a", "b"), ("c", "d")], "a", {"p": "a"}, {"p": "c"}).solve()[0] is None
