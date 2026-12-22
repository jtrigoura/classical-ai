import math

import pytest

from classical_ai.expert_system import DIAGNOSES, RULES, Engine, combine
from classical_ai.localization import error, simulate
from classical_ai.parsing import GRAMMAR, Grammar, bracket, count_parses, parse
from classical_ai.td_learning import (EMPTY, TDAgent, minimax, perfect_player, random_player,
                                      record)
from classical_ai.vision import (components, convolve, find_objects, gaussian_kernel,
                                 otsu_threshold, read_pgm, sobel, synthetic_scene)


def test_tic_tac_toe_is_a_draw():
    assert minimax(EMPTY, "X") == 0


def test_td_agent_improves():
    untrained = record(TDAgent(), random_player, 400)
    agent = TDAgent().train(20_000)
    trained = record(agent, random_player, 400)
    assert trained[0] > untrained[0]
    assert trained[2] <= 8
    assert record(agent, perfect_player, 200)[0] == 0


def test_parser_finds_a_known_tree():
    logp, tree = parse("alice saw the dog".split(), Grammar(GRAMMAR))
    assert bracket(tree) == "(S (NP (Name alice)) (VP (V saw) (NP (Det the) (N dog))))"
    expected = 0.2 * 0.5 * 0.6 * 0.5 * 0.6 * 0.6 * 0.2
    assert math.exp(logp) == pytest.approx(expected)


def test_attachment_ambiguity():
    g = Grammar(GRAMMAR)
    pp = "with the telescope".split()
    counts = [count_parses("alice saw a man".split() + pp * n, g) for n in range(4)]
    assert counts == [1, 2, 5, 14]  # Catalan numbers


def test_parser_rejects_bad_input():
    assert parse("dog the saw".split(), Grammar(GRAMMAR)) is None
    with pytest.raises(ValueError):
        Grammar("S -> a 0.5")


def test_combining_certainty_factors():
    assert combine(0.6, 0.5) == pytest.approx(0.8)
    assert combine(-0.6, -0.5) == pytest.approx(-0.8)
    assert combine(0.6, -0.4) == pytest.approx(1 / 3)
    assert combine(1, -1) == 0


def consult(answers):
    asked = []

    def ask(fact):
        asked.append(fact)
        return answers.get(fact, -1.0)

    engine = Engine(RULES, ask)
    return engine, engine.diagnose(DIAGNOSES), asked


def test_expert_system_diagnoses():
    engine, found, asked = consult({"no link light": 1, "works with another cable": 1})
    assert found[0][0] == "bad cable"
    assert found[0][1] == pytest.approx(0.8 * 0.95)
    assert len(asked) == len(set(asked))
    assert "address starts with 169.254" not in asked  # irrelevant once the link is down
    assert any("R1" in line for line in engine.explain("bad cable"))
    _, found, _ = consult({"can ping an ip address": 1})
    assert [d for d, _ in found] == ["dns failure"]


def test_error_wraps_around():
    assert error((1, 50), (99, 50)) == pytest.approx(2)


def test_particle_filter_converges_and_recovers():
    finals = [simulate(n=400, seed=s) for s in range(5)]
    assert sorted(e[29] for e in finals)[2] < 6
    assert sorted(e[59] for e in finals)[2] < 6


def test_filters_on_simple_images():
    flat = [[7.0] * 6 for _ in range(6)]
    assert all(v == pytest.approx(7) for row in convolve(flat, gaussian_kernel()) for v in row)
    assert all(v == 0 for row in sobel(flat) for v in row)
    step = [[0, 0, 0, 100, 100, 100]] * 4
    assert sobel(step)[1] == [0, 0, 400, 400, 0, 0]
    assert 0 <= otsu_threshold(step) < 100


def test_components_are_eight_connected():
    mask = [[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 1]]
    assert [len(b) for b in components(mask)] == [2, 2]


@pytest.mark.parametrize("seed", range(3))
def test_counts_objects_in_noise(seed):
    assert len(find_objects(synthetic_scene(seed=seed))) == 4


def test_read_pgm(tmp_path):
    (tmp_path / "a.pgm").write_bytes(b"P2\n# note\n2 2\n255\n0 10\n20 255\n")
    (tmp_path / "b.pgm").write_bytes(b"P5 2 2 255\n" + bytes([0, 10, 20, 255]))
    assert read_pgm(tmp_path / "a.pgm") == read_pgm(tmp_path / "b.pgm") == [[0, 10], [20, 255]]
    (tmp_path / "c.pgm").write_bytes(b"P5 9 9 255\nxx")
    with pytest.raises(ValueError):
        read_pgm(tmp_path / "c.pgm")
