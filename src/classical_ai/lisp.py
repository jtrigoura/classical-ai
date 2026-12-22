"""A small Lisp: lexical closures, recursion, quoting and proper tail calls.

    python -m classical_ai.lisp             start a prompt
    python -m classical_ai.lisp file.lisp   run a file
"""

import math
import operator as op
import re
import sys
from functools import reduce

TOKEN = re.compile(r"""\s*(?:;[^\n]*)?([()']|"(?:\\.|[^"])*"|[^\s()'";]+)?""")


class LispError(Exception):
    pass


class Symbol(str):
    __slots__ = ()


class Env(dict):
    def __init__(self, names=(), values=(), outer=None):
        super().__init__(zip(names, values))
        self.outer = outer

    def find(self, name):
        env = self
        while env is not None:
            if name in env:
                return env
            env = env.outer
        raise LispError(f"undefined symbol: {name}")


class Lambda:
    def __init__(self, params, body, env):
        self.params, self.body, self.env = params, body, env

    def bind(self, args):
        if len(args) != len(self.params):
            raise LispError(f"expected {len(self.params)} arguments, got {len(args)}")
        return Env(self.params, args, self.env)

    def __call__(self, *args):
        return evaluate(self.body, self.bind(args))


def tokenize(source):
    pos, tokens = 0, []
    while pos < len(source):
        m = TOKEN.match(source, pos)
        if m.end() == pos:
            raise LispError(f"cannot read: {source[pos:pos + 10]!r}")
        if m[1]:
            tokens.append(m[1])
        pos = m.end()
    return tokens


def parse(source):
    """Turn source text into a list of expressions."""
    tokens = tokenize(source)[::-1]

    def read():
        if not tokens:
            raise LispError("unexpected end of input")
        tok = tokens.pop()
        if tok == "(":
            items = []
            while tokens and tokens[-1] != ")":
                items.append(read())
            if not tokens:
                raise LispError("missing )")
            tokens.pop()
            return items
        if tok == ")":
            raise LispError("unexpected )")
        if tok == "'":
            return [Symbol("quote"), read()]
        return atom(tok)

    out = []
    while tokens:
        out.append(read())
    return out


def atom(tok):
    if tok in ("#t", "#f"):
        return tok == "#t"
    if tok[0] == '"':
        return re.sub(r"\\(.)", lambda m: {"n": "\n"}.get(m[1], m[1]), tok[1:-1])
    for kind in (int, float):
        try:
            return kind(tok)
        except ValueError:
            pass
    return Symbol(tok)


def evaluate(x, env):
    # Tail positions loop instead of recursing, so tail calls use no stack.
    while True:
        if isinstance(x, Symbol):
            return env.find(x)[x]
        if not isinstance(x, list):
            return x
        if not x:
            return []
        head = x[0] if isinstance(x[0], Symbol) else None
        if head == "quote":
            return x[1]
        if head == "if":
            if evaluate(x[1], env) is not False:
                x = x[2]
            elif len(x) > 3:
                x = x[3]
            else:
                return None
        elif head == "cond":
            for test, result in x[1:]:
                if test == "else" or evaluate(test, env) is not False:
                    x = result
                    break
            else:
                return None
        elif head == "define":
            if isinstance(x[1], list):  # (define (name args...) body...)
                env[x[1][0]] = Lambda(x[1][1:], [Symbol("begin"), *x[2:]], env)
            else:
                env[x[1]] = evaluate(x[2], env)
            return None
        elif head == "set!":
            env.find(x[1])[x[1]] = evaluate(x[2], env)
            return None
        elif head == "lambda":
            return Lambda(x[1], [Symbol("begin"), *x[2:]], env)
        elif head == "let":
            env = Env([n for n, _ in x[1]], [evaluate(v, env) for _, v in x[1]], env)
            x = [Symbol("begin"), *x[2:]]
        elif head == "begin":
            for part in x[1:-1]:
                evaluate(part, env)
            x = x[-1]
        elif head in ("and", "or"):
            value = head == "and"
            for part in x[1:]:
                value = evaluate(part, env)
                if (value is False) == (head == "and"):
                    break
            return value
        else:
            f, *args = [evaluate(part, env) for part in x]
            if isinstance(f, Lambda):
                x, env = f.body, f.bind(args)
            elif callable(f):
                return f(*args)
            else:
                raise LispError(f"not a function: {show(f)}")


def show(x):
    if x is True or x is False:
        return "#t" if x else "#f"
    if isinstance(x, list):
        return "(" + " ".join(map(show, x)) + ")"
    if isinstance(x, Symbol) or not isinstance(x, str):
        return "<lambda>" if isinstance(x, Lambda) else str(x)
    return '"' + x.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _head(xs, take):
    if not isinstance(xs, list) or not xs:
        raise LispError("expected a non-empty list")
    return take(xs)


def _compare(f):
    return lambda *xs: all(f(a, b) for a, b in zip(xs, xs[1:]))


def standard_env():
    env = Env()
    env.update({
        "+": lambda *xs: sum(xs), "*": lambda *xs: math.prod(xs),
        "-": lambda a, *xs: a - sum(xs) if xs else -a,
        "/": lambda a, *xs: reduce(op.truediv, xs, a),
        "quotient": op.floordiv, "mod": op.mod, "sqrt": math.sqrt, "abs": abs,
        "=": _compare(op.eq), "<": _compare(op.lt), ">": _compare(op.gt),
        "<=": _compare(op.le), ">=": _compare(op.ge),
        "equal?": op.eq, "not": lambda x: x is False,
        "car": lambda xs: _head(xs, lambda v: v[0]),
        "cdr": lambda xs: _head(xs, lambda v: v[1:]),
        "cons": lambda a, xs: [a, *xs], "list": lambda *xs: list(xs),
        "append": lambda *xs: sum(xs, []), "length": len,
        "null?": lambda x: x == [], "list?": lambda x: isinstance(x, list),
        "number?": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
        "symbol?": lambda x: isinstance(x, Symbol),
        "map": lambda f, *xs: [f(*a) for a in zip(*xs)],
        "filter": lambda f, xs: [a for a in xs if f(a) is not False],
        "apply": lambda f, xs: f(*xs),
        "display": lambda x: print(x if isinstance(x, str) else show(x)),
    })
    return env


def run(source, env=None):
    """Evaluate every expression and return the last value."""
    env = standard_env() if env is None else env
    result = None
    for expr in parse(source):
        result = evaluate(expr, env)
    return result


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            run(f.read())
        return
    env = standard_env()
    while True:
        try:
            result = run(input("lisp> "), env)
            if result is not None:
                print(show(result))
        except EOFError:
            return
        except (LispError, TypeError, ValueError, ArithmeticError, IndexError) as e:
            print("error:", e)


if __name__ == "__main__":
    main()
