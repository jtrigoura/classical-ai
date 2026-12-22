"""A backward-chaining expert system with MYCIN-style certainty factors.

    python -m classical_ai.expert_system    diagnose a network problem
"""

from dataclasses import dataclass

THRESHOLD = 0.2  # a premise at or below this certainty does not fire its rule


@dataclass(frozen=True)
class Rule:
    name: str
    premises: tuple  # facts that must hold; a leading "not " negates
    conclusion: str
    cf: float


def combine(a, b):
    """Merge two certainty factors, each in [-1, 1], that bear on the same fact."""
    if a >= 0 and b >= 0:
        return a + b * (1 - a)
    if a < 0 and b < 0:
        return a + b * (1 + a)
    if min(abs(a), abs(b)) == 1:
        return 0.0  # flat contradiction
    return (a + b) / (1 - min(abs(a), abs(b)))


class Engine:
    """`ask` is called for facts that no rule concludes, and only when they are needed."""

    def __init__(self, rules, ask):
        self.rules = rules
        self.ask = ask
        self.known = {}
        self.fired = {}  # fact -> [(rule, certainty contributed)]
        self.answered = set()

    def certainty(self, fact):
        if fact.startswith("not "):
            return -self.certainty(fact[4:])
        if fact in self.known:
            return self.known[fact]
        relevant = [r for r in self.rules if r.conclusion == fact]
        if not relevant:
            self.answered.add(fact)
            self.known[fact] = self.ask(fact)
            return self.known[fact]
        total, used = 0.0, []
        for rule in relevant:
            weakest = 1.0
            for premise in rule.premises:
                weakest = min(weakest, self.certainty(premise))
                if weakest <= THRESHOLD:
                    break  # the rule cannot fire, so ask nothing further for it
            else:
                used.append((rule, weakest * rule.cf))
                total = combine(total, weakest * rule.cf)
        self.known[fact], self.fired[fact] = total, used
        return total

    def diagnose(self, goals):
        ranked = sorted(((self.certainty(g), g) for g in goals), reverse=True)
        return [(g, cf) for cf, g in ranked if cf > THRESHOLD]

    def explain(self, fact, indent=0):
        """Lines showing which rules and answers support a fact."""
        pad = "  " * indent
        bare = fact.removeprefix("not ")
        source = "you said" if bare in self.answered else "concluded"
        lines = [f"{pad}{fact} ({self.certainty(fact):+.2f}, {source})"]
        for rule, cf in self.fired.get(bare, []):
            lines.append(f"{pad}  by {rule.name} ({cf:+.2f}), because:")
            for premise in rule.premises:
                lines += self.explain(premise, indent + 2)
        return lines


RULES = [
    Rule("R1", ("no link light",), "physical fault", 0.8),
    Rule("R2", ("physical fault", "works with another cable"), "bad cable", 0.95),
    Rule("R3", ("physical fault", "not works with another cable"), "bad network card", 0.7),
    Rule("R4", ("not no link light", "address starts with 169.254"), "dhcp failure", 0.9),
    Rule("R5", ("not no link light", "not address starts with 169.254",
                "can ping an ip address", "not can open sites by name"), "dns failure", 0.9),
    Rule("R6", ("other devices are offline too", "not can ping an ip address"),
         "provider outage", 0.7),
    Rule("R7", ("router shows red light",), "provider outage", 0.5),
]
DIAGNOSES = ("bad cable", "bad network card", "dhcp failure", "dns failure", "provider outage")


def ask_user(fact):
    answers = {"y": 1.0, "yes": 1.0, "n": -1.0, "no": -1.0, "probably": 0.6, "?": 0.0}
    while True:
        reply = input(f"{fact}? [y / n / probably / ?] ").strip().lower()
        if reply in answers:
            return answers[reply]


def main():
    engine = Engine(RULES, ask_user)
    found = engine.diagnose(DIAGNOSES)
    if not found:
        print("No diagnosis is supported by those answers.")
    for goal, _ in found:
        print()
        print("\n".join(engine.explain(goal)))


if __name__ == "__main__":
    main()
