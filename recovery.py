"""Causal online MOT with isolated lifecycle and relinking switches."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from lifecycle import Lifecycle
from tracker import BoxKalman, iou_matrix

Box = NDArray[np.float64]


@dataclass
class Candidate:
    identity: int
    motion: BoxKalman
    life: Lifecycle
    box: Box


@dataclass(frozen=True)
class Policy:
    max_age: int = 12
    min_hits: int = 1
    recent_first: bool = False
    relink: bool = False


POLICIES = {
    "base": Policy(),
    "age": Policy(24),
    "confirm": Policy(min_hits=2),
    "priority": Policy(recent_first=True),
    "relink": Policy(relink=True),
    "joint": Policy(24, 2, True, True),
}


def assign(overlap: Box, threshold: float) -> list[tuple[int, int]]:
    if not overlap.size:
        return []
    ok = overlap >= threshold
    rows, cols = linear_sum_assignment(
        np.where(ok, 1 - overlap, max(overlap.shape) + 1)
    )
    return [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if ok[i, j]]


class RecoveryTracker:
    def __init__(self, policy: Policy):
        self.policy = policy
        self.tracks: list[Candidate] = []
        self.next_id = 1
        self.frame = 0

    def step(self, frame: int, boxes: Box) -> list[int]:
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if (
            frame != self.frame + 1
            or not np.isfinite(boxes).all()
            or np.any(boxes[:, 2:] <= 0)
        ):
            raise ValueError("invalid frame or rectangle")
        self.frame = frame
        predictions = [track.motion.predict() for track in self.tracks]
        overlap = iou_matrix(predictions, boxes)
        ids = [0] * len(boxes)
        available = list(range(len(boxes)))
        links = {}
        recent = [i for i, t in enumerate(self.tracks) if not t.life.misses]
        missing = [i for i, t in enumerate(self.tracks) if t.life.misses]
        groups = (
            [recent, missing]
            if self.policy.recent_first
            else [list(range(len(self.tracks)))]
        )
        for group in groups:
            for i, j in assign(overlap[np.ix_(group, available)], 0.30):
                links[group[i]] = available[j]
            available = [j for j in available if j not in links.values()]
        if self.policy.relink:
            # Conservative second chance using only the last observed box.
            dormant = [i for i in missing if i not in links]
            scores = iou_matrix([self.tracks[i].box for i in dormant], boxes[available])
            for i, j in assign(scores, 0.50):
                links[dormant[i]] = available[j]
            available = [j for j in available if j not in links.values()]
        for i, t in enumerate(self.tracks):
            t.life.update(frame, i in links)
            if i in links:
                j = links[i]
                t.box = boxes[j].copy()
                t.motion.update(t.box)
                if t.life.status == "confirmed":
                    ids[j] = t.identity
        self.tracks = [t for t in self.tracks if t.life.status != "deleted"]
        for j in available:
            life = Lifecycle(self.policy.max_age, self.policy.min_hits)
            life.update(frame, True)
            self.tracks.append(
                Candidate(self.next_id, BoxKalman(boxes[j]), life, boxes[j].copy())
            )
            if life.status == "confirmed":
                ids[j] = self.next_id
            self.next_id += 1
        return ids
