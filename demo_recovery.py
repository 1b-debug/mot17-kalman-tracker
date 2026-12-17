"""Four synthetic frames. No network, downloaded detector or GT required."""

from recovery import POLICIES, RecoveryTracker


def run(method: str) -> list[list[int]]:
    tracker = RecoveryTracker(POLICIES[method])
    boxes = [[[0, 0, 10, 20]], [[4, 0, 10, 20]], [], [[4, 0, 10, 20]]]
    return [tracker.step(i, det) for i, det in enumerate(boxes, 1)]


if __name__ == "__main__":
    for method, final_id in (("base", 2), ("relink", 1)):
        ids = run(method)
        if ids != [[1], [1], [], [final_id]]:
            raise RuntimeError(f"unexpected {method} result {ids}")
        print(method, ids)
