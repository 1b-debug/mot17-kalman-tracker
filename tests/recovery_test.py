import numpy as np
import pytest

from lifecycle import Lifecycle
from recovery import POLICIES, RecoveryTracker, assign
from tracker import hungarian


def test_life():
    life = Lifecycle(1, 2)
    with pytest.raises(ValueError):
        life.update(0, False)
    assert life.update(0, True) == "tentative"
    assert life.update(1, False) == "lost"
    assert life.update(2, True) == "confirmed" and life.recovered
    assert life.update(3, False) == "lost" and not life.recovered
    assert life.update(4, False) == "deleted"
    with pytest.raises(ValueError):
        life.update(5, True)


@pytest.mark.parametrize("shape", [(1, 3), (3, 2), (5, 5), (0, 3)])
def test_assignment(shape):
    for s in range(10):
        iou = np.random.default_rng(s).integers(0, 6, shape) / 5
        cost = np.where(iou >= 0.3, 1 - iou, max(shape) + 1)
        reference = [(i, j) for i, j in hungarian(cost) if iou[i, j] >= 0.3]
        pairs = assign(iou, 0.3)
        assert len(pairs) == len(reference)
        assert sum(cost[p] for p in pairs) == pytest.approx(
            sum(cost[p] for p in reference)
        )


def test_gap():
    for method in POLICIES:
        tracker = RecoveryTracker(POLICIES[method])
        box = [[10.0, 10.0, 10.0, 20.0]]
        assert tracker.step(1, box) == ([0] if method in ("joint", "confirm") else [1])
        assert tracker.step(2, box) == [1]
        for frame in range(3, 16):
            assert tracker.step(frame, []) == []
        assert tracker.step(16, box) == (
            [1] if method in ("age", "joint") else [0] if method == "confirm" else [2]
        )
        with pytest.raises(ValueError):
            tracker.step(16, box)
