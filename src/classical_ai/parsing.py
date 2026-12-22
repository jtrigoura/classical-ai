"""Probabilistic context-free parsing with the CKY algorithm.

    python -m classical_ai.parsing "the dog saw a man in the park"
"""

import math
import sys
from collections import defaultdict

GRAMMAR = """
S  -> NP VP 1.0
NP -> Det N 0.6 | NP PP 0.2 | Name 0.2
VP -> V NP 0.6 | VP PP 0.3 | V 0.1
PP -> P NP 1.0
Det -> the 0.6 | a 0.4
N  -> dog 0.2 | man 0.2 | telescope 0.2 | park 0.2 | robot 0.2
Name -> alice 0.5 | bob 0.5
V  -> saw 0.5 | chased 0.3 | slept 0.2
P  -> with 0.5 | in 0.5
"""


class Grammar:
    """Right-hand sides are one or two symbols. Unary chains are handled in the parser."""

    def __init__(self, text, start="S"):
        self.start = start
        self.unary, self.binary = defaultdict(list), defaultdict(list)
        self.nonterminals = set()
        totals = defaultdict(float)
        for line in filter(None, map(str.strip, text.splitlines())):
            left, right = (s.strip() for s in line.split("->"))
            self.nonterminals.add(left)
            for option in right.split("|"):
                *symbols, p = option.split()
                totals[left] += float(p)
                if len(symbols) == 1:
                    self.unary[symbols[0]].append((left, math.log(float(p))))
                elif len(symbols) == 2:
                    self.binary[tuple(symbols)].append((left, math.log(float(p))))
                else:
                    raise ValueError(f"need one or two symbols: {option.strip()}")
        for left, total in totals.items():
            if abs(total - 1) > 1e-9:
                raise ValueError(f"probabilities for {left} sum to {total}")


def parse(words, grammar):
    """Return (log probability, tree) for the best parse, or None."""
    n = len(words)
    chart = defaultdict(dict)  # (i, j) -> {symbol: (log p, tree)}

    def offer(cell, symbol, logp, tree):
        """Record an entry if it is the best so far, then follow unary rules up."""
        if symbol not in cell or logp > cell[symbol][0]:
            cell[symbol] = logp, tree
            for left, p in grammar.unary[symbol]:
                offer(cell, left, logp + p, (left, tree))

    for i, w in enumerate(words):
        for left, p in grammar.unary[w]:
            offer(chart[i, i + 1], left, p, (left, w))
    for width in range(2, n + 1):
        for i in range(n - width + 1):
            cell = chart[i, i + width]
            for k in range(i + 1, i + width):
                for b, (pb, tb) in chart[i, k].items():
                    for c, (pc, tc) in chart[k, i + width].items():
                        for left, p in grammar.binary.get((b, c), ()):
                            offer(cell, left, p + pb + pc, (left, tb, tc))
    return chart[0, n].get(grammar.start)


def count_parses(words, grammar):
    """Number of distinct parse trees. Assumes the grammar has no unary cycles."""
    memo = {}

    def trees(symbol, i, j):
        key = symbol, i, j
        if key not in memo:
            total = int(j == i + 1 and words[i] == symbol)
            for right, lefts in grammar.unary.items():
                if any(left == symbol for left, _ in lefts):
                    total += trees(right, i, j)
            for (b, c), lefts in grammar.binary.items():
                if any(left == symbol for left, _ in lefts):
                    total += sum(trees(b, i, k) * trees(c, k, j) for k in range(i + 1, j))
            memo[key] = total
        return memo[key]

    return trees(grammar.start, 0, len(words))


def bracket(tree):
    if isinstance(tree, str):
        return tree
    return f"({tree[0]} {' '.join(map(bracket, tree[1:]))})"


def main():
    sentence = " ".join(sys.argv[1:]) or "alice saw a man with the telescope"
    words, grammar = sentence.lower().split(), Grammar(GRAMMAR)
    best = parse(words, grammar)
    if best is None:
        sys.exit(f"no parse for: {sentence}")
    print(f"{count_parses(words, grammar)} parses, best has probability {math.exp(best[0]):.2e}")
    print(bracket(best[1]))


if __name__ == "__main__":
    main()
