"""A small Prolog: unification, backtracking, lists, arithmetic and negation as failure.

    python -m classical_ai.prolog examples/family.pl "ancestor(X, carol)"
"""

import operator as op
import re
import sys
from dataclasses import dataclass
from itertools import count

TOKEN = re.compile(
    r"\s+|%[^\n]*|(?P<num>\d+)|(?P<var>[A-Z_]\w*)|(?P<atom>[a-z]\w*|'[^']*')"
    r"|(?P<op>:-|\\\+|\\=|=:=|=<|>=|//|[()\[\],.|=<>+\-*])")
PRECEDENCE = {"=": 1, "\\=": 1, "is": 1, "<": 1, ">": 1, "=<": 1, ">=": 1, "=:=": 1,
              "+": 2, "-": 2, "*": 3, "//": 3, "mod": 3}
ARITH = {"+": op.add, "-": op.sub, "*": op.mul, "//": op.floordiv, "mod": op.mod}
COMPARE = {"<": op.lt, ">": op.gt, "=<": op.le, ">=": op.ge, "=:=": op.eq}


class PrologError(Exception):
    pass


@dataclass(frozen=True)
class Var:
    name: str
    id: int = 0


@dataclass(frozen=True)
class Term:
    name: str
    args: tuple = ()

    def __str__(self):
        if self.name == "." and len(self.args) == 2:
            items, t = [], self
            while isinstance(t, Term) and t.name == "." and len(t.args) == 2:
                items.append(str(t.args[0]))
                t = t.args[1]
            tail = "" if t == NIL else f"|{show(t)}"
            return f"[{', '.join(items)}{tail}]"
        if self.name in PRECEDENCE and len(self.args) == 2:
            return f"{show(self.args[0])} {self.name} {show(self.args[1])}"
        return self.name + (f"({', '.join(map(show, self.args))})" if self.args else "")


NIL = Term("[]")


def show(t):
    return f"_{t.name}" if isinstance(t, Var) else str(t)


class Parser:
    def __init__(self, text):
        self.tokens, pos = [], 0
        while pos < len(text):
            m = TOKEN.match(text, pos)
            if not m:
                raise PrologError(f"cannot read: {text[pos:pos + 10]!r}")
            if m.lastgroup:
                self.tokens.append((m.lastgroup, m[0]))
            pos = m.end()
        self.tokens.append(("end", ""))
        self.i = 0
        self.fresh = count(1)

    def peek(self):
        return self.tokens[self.i][1]

    def next(self, expected=None):
        kind, text = self.tokens[self.i]
        if expected is not None and text != expected:
            raise PrologError(f"expected {expected!r}, found {text!r}")
        self.i += 1
        return kind, text

    def clauses(self):
        while self.tokens[self.i][0] != "end":
            head, body = self.expr(), []
            if self.peek() == ":-":
                self.next()
                body = self.goals()
            self.next(".")
            yield head, body

    def goals(self):
        out = [self.goal()]
        while self.peek() == ",":
            self.next()
            out.append(self.goal())
        return out

    def goal(self):
        if self.peek() == "\\+":
            self.next()
            return Term("\\+", (self.goal(),))
        return self.expr()

    def expr(self, level=1):
        left = self.primary()
        while PRECEDENCE.get(self.peek(), 0) >= level:
            name = self.next()[1]
            left = Term(name, (left, self.expr(PRECEDENCE[name] + 1)))
        return left

    def primary(self):
        kind, text = self.next()
        if kind == "num":
            return int(text)
        if kind == "var":
            # Every underscore is a different variable.
            return Var("_", next(self.fresh)) if text == "_" else Var(text)
        if kind == "atom":
            args = ()
            if self.peek() == "(":
                self.next()
                args = tuple(self.sequence())
                self.next(")")
            return Term(text.strip("'"), args)
        if text == "(":
            inner = self.expr()
            self.next(")")
            return inner
        if text == "-":
            value = self.primary()
            return -value if isinstance(value, int) else Term("-", (0, value))
        if text == "[":
            if self.peek() == "]":
                self.next()
                return NIL
            items, tail = self.sequence(), NIL
            if self.peek() == "|":
                self.next()
                tail = self.expr()
            self.next("]")
            for item in reversed(items):
                tail = Term(".", (item, tail))
            return tail
        raise PrologError(f"unexpected {text!r}")

    def sequence(self):
        items = [self.expr()]
        while self.peek() == ",":
            self.next()
            items.append(self.expr())
        return items


def walk(t, s):
    while isinstance(t, Var) and t in s:
        t = s[t]
    return t


def resolve(t, s):
    """Substitute all the way down."""
    t = walk(t, s)
    if isinstance(t, Term) and t.args:
        return Term(t.name, tuple(resolve(a, s) for a in t.args))
    return t


def occurs(v, t, s):
    t = walk(t, s)
    return t == v or (isinstance(t, Term) and any(occurs(v, a, s) for a in t.args))


def unify(a, b, s):
    """Return the substitution extended to make a and b equal, or None."""
    stack = [(a, b)]
    s = dict(s)
    while stack:
        a, b = (walk(t, s) for t in stack.pop())
        if a == b:
            continue
        if isinstance(b, Var) and not isinstance(a, Var):
            a, b = b, a
        if isinstance(a, Var):
            if occurs(a, b, s):
                return None
            s[a] = b
        elif (isinstance(a, Term) and isinstance(b, Term)
              and a.name == b.name and len(a.args) == len(b.args)):
            stack.extend(zip(a.args, b.args))
        else:
            return None
    return s


def arithmetic(t, s):
    t = walk(t, s)
    if isinstance(t, int):
        return t
    if isinstance(t, Term) and t.name in ARITH and len(t.args) == 2:
        return ARITH[t.name](*(arithmetic(a, s) for a in t.args))
    raise PrologError(f"not a number: {show(t)}")


class Database:
    def __init__(self, source=""):
        self.rules = {}
        self.ids = count(1)
        for head, body in Parser(source).clauses():
            self.rules.setdefault((head.name, len(head.args)), []).append((head, body))

    def _rename(self, t, n):
        if isinstance(t, Var):
            return Var(f"{t.name}{t.id or ''}", n)
        if isinstance(t, Term) and t.args:
            return Term(t.name, tuple(self._rename(a, n) for a in t.args))
        return t

    def solve(self, goals, s):
        """Depth-first, left to right. An explicit stack keeps deep recursion safe.

        Pending goals are a linked list (goal, rest), so branches share their tails.
        """
        todo = None
        for g in reversed(goals):
            todo = (g, todo)
        stack = [(todo, s)]
        while stack:
            todo, s = stack.pop()
            if todo is None:
                yield s
                continue
            goal, rest = todo
            goal = walk(goal, s)
            if not isinstance(goal, Term):
                raise PrologError(f"cannot call {show(goal)}")
            key = goal.name, len(goal.args)
            if key == ("\\+", 1):
                if next(self.solve([goal.args[0]], s), None) is None:
                    stack.append((rest, s))
            elif key == ("=", 2) or key == ("is", 2):
                a, b = goal.args
                s2 = unify(a, arithmetic(b, s) if goal.name == "is" else b, s)
                if s2 is not None:
                    stack.append((rest, s2))
            elif key == ("\\=", 2):
                if unify(*goal.args, s) is None:
                    stack.append((rest, s))
            elif goal.name in COMPARE and len(goal.args) == 2:
                if COMPARE[goal.name](*(arithmetic(a, s) for a in goal.args)):
                    stack.append((rest, s))
            elif key in self.rules:
                branches = []
                for head, body in self.rules[key]:
                    n = next(self.ids)
                    s2 = unify(goal, self._rename(head, n), s)
                    if s2 is not None:
                        new = rest
                        for g in reversed(body):
                            new = (self._rename(g, n), new)
                        branches.append((new, s2))
                stack.extend(reversed(branches))
            else:
                raise PrologError(f"unknown predicate {goal.name}/{len(goal.args)}")

    def query(self, text):
        """Yield one {variable name: value} dict per solution."""
        goals = Parser(text.rstrip(". \n")).goals()
        names = []

        def collect(t):
            if isinstance(t, Var) and t.name != "_" and t not in names:
                names.append(t)
            elif isinstance(t, Term):
                for a in t.args:
                    collect(a)

        for g in goals:
            collect(g)
        for s in self.solve(goals, {}):
            yield {v.name: resolve(v, s) for v in names}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        db = Database(f.read())
    found = False
    for answer in db.query(sys.argv[2]):
        found = True
        print(", ".join(f"{k} = {show(v)}" for k, v in answer.items()) or "true")
    if not found:
        print("false")


if __name__ == "__main__":
    main()
