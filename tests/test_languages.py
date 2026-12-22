from pathlib import Path

import pytest

from classical_ai.lisp import LispError, parse, run, show
from classical_ai.prolog import Database, PrologError, Var, show as pshow, unify

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize("source, expected", [
    ("(+ 1 (* 2 3))", "7"),
    ("(- 5)", "-5"),
    ("'(a (b c) 1.5)", "(a (b c) 1.5)"),
    ("(let ((x 2) (y 3)) (* x y))", "6"),
    ("(cond (#f 1) ((> 2 1) 2) (else 3))", "2"),
    ("(and 1 #f (car '()))", "#f"),
    ("(or #f 3)", "3"),
    ("(map (lambda (x) (* x x)) '(1 2 3))", "(1 4 9)"),
    ("; a comment\n(length '(1 2)) ; another", "2"),
    (r'"say \"hi\""', r'"say \"hi\""'),
])
def test_lisp_expressions(source, expected):
    assert show(run(source)) == expected


def test_lisp_closures_keep_their_own_state():
    src = """(define (counter) (let ((n 0)) (lambda () (set! n (+ n 1)) n)))
             (define a (counter)) (define b (counter))
             (a) (a) (list (a) (b))"""
    assert run(src) == [3, 1]


def test_lisp_tail_calls_do_not_overflow():
    assert run("(define (loop n) (if (= n 0) 'done (loop (- n 1)))) (loop 50000)") == "done"


@pytest.mark.parametrize("bad", ["(+ 1", ")", "(foo)", "(1 2)", "((lambda (x) x))", "(car '())"])
def test_lisp_errors(bad):
    with pytest.raises(LispError):
        run(bad)


def test_lisp_derivative_example(capsys):
    run((EXAMPLES / "derivative.lisp").read_text())
    assert capsys.readouterr().out.strip() == "(+ (* 3 (+ x x)) 5)"
    assert parse("") == []


def answers(db, query, var="X"):
    return [pshow(a[var]) for a in db.query(query)]


@pytest.fixture
def family():
    return Database((EXAMPLES / "family.pl").read_text())


def test_prolog_family(family):
    assert answers(family, "ancestor(X, carol)") == ["bob", "ana"]
    assert answers(family, "cousin(carol, X)") == ["dan"]
    assert answers(family, "childless(X)") == ["carol", "chris", "dan"]
    assert list(family.query("parent(carol, bob)")) == []
    assert list(family.query("parent(ana, bob)")) == [{}]


def test_prolog_lists_run_backwards():
    db = Database("append([], L, L). append([H|T], L, [H|R]) :- append(T, L, R).")
    assert answers(db, "append([1,2], [3], X)") == ["[1, 2, 3]"]
    assert len(list(db.query("append(X, Y, [1,2,3])"))) == 4


def test_prolog_arithmetic_and_deep_recursion():
    db = Database("len([], 0). len([_|T], N) :- len(T, M), N is M + 1."
                  "down(0). down(N) :- N > 0, M is N - 1, down(M).")
    assert answers(db, "len([a,b,c], X)") == ["3"]
    assert answers(db, "X is 2 + 3 * 4 - 1") == ["13"]
    assert list(db.query("down(1500)")) == [{}]


def test_prolog_occurs_check():
    x = Var("X")
    from classical_ai.prolog import Term
    assert unify(x, Term("f", (x,)), {}) is None


def test_prolog_queens():
    db = Database((EXAMPLES / "queens.pl").read_text())
    assert len(list(db.query("queens([1,2,3,4,5,6], Q)"))) == 4


@pytest.mark.parametrize("query", ["nope(X)", "X is foo + 1", "p(", "X < 3"])
def test_prolog_errors(query):
    with pytest.raises(PrologError):
        list(Database("p(1).").query(query))
