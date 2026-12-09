"""Deterministic pilot with synthetic capacities and normalized travel costs."""
from dataclasses import dataclass
from itertools import permutations, product
from math import hypot


@dataclass(frozen=True)
class Outcome:
    route: tuple
    elapsed: float
    energy: float
    total: int
    recovered: bool


def run(dive_cost=3, deep_capacity=4, missing=3, deadline=10, energy_budget=12):
    dock = (0, 0, 0)
    locations = {"east": (1, 0, 0), "west": (-1, 0, 0), "deep": (0, 0, 1)}
    capacities = {"east": 8, "west": 8, "deep": deep_capacity}
    required = {"east": 2, "west": 0, "deep": missing}
    results = {}

    for geometry in ("fixed", "3d"):
        # The synthetic deep link has zero capacity from the shallow plane.
        reachable = ("east", "west") if geometry == "fixed" else tuple(locations)
        candidates = []
        for length in range(len(reachable) + 1):
            for route in permutations(reachable, length):
                points = (dock, *(locations[node] for node in route), dock)
                travel = sum(
                    hypot(a[0] - b[0], a[1] - b[1])
                    + dive_cost * abs(a[2] - b[2])
                    for a, b in zip(points, points[1:])
                )
                total = sum(capacities[node] for node in route)
                elapsed = travel + length
                energy = travel + length + 0.1 * total
                if elapsed <= deadline and energy <= energy_budget:
                    recovered = all(
                        amount <= (capacities[node] if node in route else 0)
                        for node, amount in required.items()
                    )
                    candidates.append(Outcome(route, elapsed, energy, total, recovered))

        results[f"{geometry}/throughput"] = max(
            candidates, key=lambda item: (item.total, -item.elapsed, -item.energy)
        )
        results[f"{geometry}/recovery"] = max(
            candidates,
            key=lambda item: (item.recovered, -item.elapsed if item.recovered else item.total,
                              -item.energy),
        )

    return results


def main():
    for label, result in run().items():
        print(f"{label:18} route={','.join(result.route):10} "
              f"time={result.elapsed:g} energy={result.energy:g} "
              f"blocks={result.total} recovered={result.recovered}")
    wins = 0
    trials = 0
    for dive_cost, capacity, missing in product(range(1, 6), range(1, 7), range(1, 7)):
        results = run(dive_cost, capacity, missing)
        wins += [label for label, value in results.items() if value.recovered] == [
            "3d/recovery"
        ]
        trials += 1
    print(f"Synthetic grid points where only 3d/recovery succeeds: {wins}/{trials}")


if __name__ == "__main__":
    main()
