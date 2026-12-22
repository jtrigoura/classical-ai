"""Robot localization with a particle filter.

    python -m classical_ai.localization

A robot drives around a square arena, measuring noisy distances to four beacons.
It starts with no idea where it is. The filter also has to survive a "kidnapping",
when the robot is picked up and put down somewhere else.
"""

import math
import random

SIZE = 100.0
BEACONS = ((15, 10), (85, 25), (30, 90), (70, 75))
TURN_NOISE, MOVE_NOISE, RANGE_NOISE = 0.05, 0.5, 4.0


def move(pose, turn, forward, rng):
    """Turn, then drive. The arena wraps around at its edges."""
    x, y, heading = pose
    heading = (heading + turn + rng.gauss(0, TURN_NOISE)) % math.tau
    d = forward + rng.gauss(0, MOVE_NOISE)
    return (x + d * math.cos(heading)) % SIZE, (y + d * math.sin(heading)) % SIZE, heading


def ranges(pose):
    return [math.dist(pose[:2], b) for b in BEACONS]


def sense(pose, rng):
    return [d + rng.gauss(0, RANGE_NOISE) for d in ranges(pose)]


def random_pose(rng):
    return rng.uniform(0, SIZE), rng.uniform(0, SIZE), rng.uniform(0, math.tau)


class ParticleFilter:
    def __init__(self, n=1000, inject=0.02, seed=0):
        self.rng = random.Random(seed)
        self.particles = [random_pose(self.rng) for _ in range(n)]
        self.inject = inject  # share replaced by random poses, for recovering when lost

    def update(self, turn, forward, measured):
        moved = [move(p, turn, forward, self.rng) for p in self.particles]
        logs = [-sum((m - d) ** 2 for m, d in zip(measured, ranges(p))) / (2 * RANGE_NOISE**2)
                for p in moved]
        top = max(logs)  # subtracting the maximum avoids all weights rounding to zero
        weights = [math.exp(v - top) for v in logs]
        fresh = int(len(moved) * self.inject)
        self.particles = self._resample(moved, weights, len(moved) - fresh)
        self.particles += [random_pose(self.rng) for _ in range(fresh)]

    def _resample(self, particles, weights, n):
        """Systematic resampling: one random offset, then evenly spaced picks."""
        step = sum(weights) / n
        target = self.rng.random() * step
        out, i, cumulative = [], 0, weights[0]
        for _ in range(n):
            while cumulative < target and i < len(particles) - 1:
                i += 1
                cumulative += weights[i]
            out.append(particles[i])
            target += step
        return out

    def estimate(self):
        """Circular mean on each axis, because the arena wraps."""
        def mean(axis):
            angles = [p[axis] / SIZE * math.tau for p in self.particles]
            a = math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles)))
            return a % math.tau / math.tau * SIZE
        return mean(0), mean(1)


def error(a, b):
    """Shortest distance between two points in the wrapped arena."""
    gaps = (min(abs(p - q), SIZE - abs(p - q)) for p, q in zip(a[:2], b[:2]))
    return math.hypot(*gaps)


def simulate(steps=60, kidnap_at=30, n=1000, inject=0.02, seed=0):
    """Return the position error after every step."""
    rng = random.Random(seed)
    robot = random_pose(rng)
    pf = ParticleFilter(n, inject, seed + 1000)
    errors = []
    for t in range(steps):
        if t == kidnap_at:
            robot = random_pose(rng)
        turn = rng.uniform(-0.4, 0.4)
        robot = move(robot, turn, 3, rng)
        pf.update(turn, 3, sense(robot, rng))
        errors.append(error(robot, pf.estimate()))
    return errors


def main():
    runs = 12
    print(f"median position error over {runs} runs, robot kidnapped before step 31")
    print("step:            " + "".join(f"{s:7}" for s in (1, 5, 30, 31, 35, 60)))
    for inject in (0.0, 0.02):
        trials = [simulate(n=500, inject=inject, seed=s) for s in range(runs)]
        cells = [sorted(t[s - 1] for t in trials)[runs // 2] for s in (1, 5, 30, 31, 35, 60)]
        print(f"injecting {inject:4.0%}:  " + "".join(f"{c:7.1f}" for c in cells))


if __name__ == "__main__":
    main()
