# Classical AI in Python

Working versions of the main ideas in Russell and Norvig's *Artificial Intelligence: A Modern Approach*, using only the Python standard library. The topics follow the syllabus of FIU's CAP 5602.

| Topic | Module | What it does |
| --- | --- | --- |
| AI languages | `lisp` | Lisp interpreter with closures and proper tail calls |
| AI languages, automated reasoning | `prolog` | Prolog interpreter with unification, backtracking, lists and negation as failure |
| Intelligent agents | `agents` | Reflex and model-based vacuum agents compared on 200 random rooms |
| Problem solving | `search` | Breadth-first, iterative deepening and A* on the Rush Hour car puzzle |
| Games | `games` | Connect Four with alpha-beta pruning and a transposition table |
| Constraint satisfaction | `csp` | AC-3 and backtracking for Sudoku and map coloring |
| Classical planning | `planning` | STRIPS planner for blocks world and package delivery |
| Learning | `td_learning` | Learns tic-tac-toe from self-play, graded against perfect play |
| Natural language processing | `parsing` | Probabilistic CKY parser that ranks ambiguous readings |
| Expert systems | `expert_system` | Diagnoses network faults with certainty factors and explains why |
| Image processing | `vision` | Counts objects in a noisy image and traces their edges |
| Robotics | `localization` | Particle filter that finds a lost robot |

Neural networks are also on the syllabus. They are in my machine learning repository, [ml-from-scratch](https://github.com/jtrigoura/ml-from-scratch).

## Run it

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest
python -m classical_ai.games              # play Connect Four
python -m classical_ai.expert_system      # answer questions, get a diagnosis
python -m classical_ai.lisp examples/derivative.lisp
python -m classical_ai.prolog examples/family.pl "cousin(carol, X)"
python -m classical_ai.prolog examples/queens.pl "queens([1,2,3,4,5,6], Qs)"
```

Every other module also runs with `python -m classical_ai.<name>` and prints the numbers below.

## What the numbers show

**Memory beats reflexes.** The reflex vacuum cleans 190 of 200 rooms within 2000 steps, with a median of 665 steps. The agent that builds a map cleans all 200 with a median of 114, and knows when to stop.

**Pruning is free.** Connect Four positions visited from the same opening. All three searches return the same value:

| Depth | Minimax | Alpha-beta | With table |
| --- | --- | --- | --- |
| 4 | 2,716 | 447 | 418 |
| 5 | 18,934 | 2,679 | 2,092 |
| 6 | 127,052 | 5,980 | 4,125 |

**A better heuristic is not always faster.** On the hard Rush Hour board (26 moves) A* expands 629 states against 824 for breadth-first search, but takes longer because each estimate costs more than expanding a state. These boards are too small for the heuristic to pay off.

**Giving up guarantees can be worth it.** For the delivery problem the admissible heuristic expands 158 states and the additive one 14. Both find 10-step plans, but only the first promises the shortest.

**Self-play is enough for tic-tac-toe.** Games won, drawn and lost out of 1000 against a perfect opponent:

| Self-play games | Won | Drawn | Lost |
| --- | --- | --- | --- |
| 0 | 0 | 129 | 871 |
| 5,000 | 0 | 858 | 142 |
| 50,000 | 0 | 1000 | 0 |

**A confident filter cannot recover.** Halfway through each run the robot is picked up and moved. The plain particle filter ends 45 units off, with every particle in the wrong place. Replacing 2% of particles with random guesses brings the error back under 2.

## Limits

- The Prolog has no cut, no `assert` and no user-defined operators.
- The Lisp has no macros, and deep recursion outside tail position hits Python's limit.
- The parser knows a dozen words. Its probabilities are set by hand, not learned from a corpus.
- The network rules are illustrative, and their certainty factors are rough estimates.
- The vision code expects bright objects on a dark background.

## References

Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*, 3rd edition (2010). The hard Sudoku comes from Norvig's essay *Solving Every Sudoku Puzzle*. The certainty factor rules follow MYCIN.
