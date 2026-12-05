"""IoU, Hungarian assignment, and a constant-velocity Kalman tracker."""

from dataclasses import dataclass

import numpy as np


def iou_matrix(left, right):
    """Pairwise IoU of x, y, width, height boxes in pixels."""
    left, right = np.asarray(left).reshape(-1, 4), np.asarray(right).reshape(-1, 4)
    top_left = np.maximum(left[:, None, :2], right[None, :, :2])
    bottom_right = np.minimum(left[:, None, :2] + left[:, None, 2:], right[None, :, :2] + right[None, :, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=2)
    union = left[:, 2:].prod(axis=1)[:, None] + right[:, 2:].prod(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)


def hungarian(cost):
    """Minimum-cost rectangular assignment using dual potentials and augmenting paths."""
    cost = np.asarray(cost, dtype=float)
    if not cost.size:
        return []
    transpose = cost.shape[0] > cost.shape[1]
    if transpose:
        cost = cost.T
    rows, columns = cost.shape
    u, v = np.zeros(rows + 1), np.zeros(columns + 1)
    owner = np.zeros(columns + 1, dtype=int)
    previous = np.zeros(columns + 1, dtype=int)

    for row in range(1, rows + 1):
        owner[0] = row
        column = 0
        slack = np.full(columns + 1, np.inf)
        used = np.zeros(columns + 1, dtype=bool)
        while True:
            used[column] = True
            active = owner[column]
            reduced_cost = cost[active - 1] - u[active] - v[1:]
            improvement = (~used[1:]) & (reduced_cost < slack[1:])
            slack[1:][improvement] = reduced_cost[improvement]
            previous[1:][improvement] = column
            candidates = np.where(used, np.inf, slack)
            next_column = int(np.argmin(candidates))
            delta = candidates[next_column]
            u[owner[used]] += delta
            v[used] -= delta
            slack[~used] -= delta
            column = next_column
            if owner[column] == 0:
                break
        while column:
            prior = previous[column]
            owner[column] = owner[prior]
            column = prior

    pairs = [(row - 1, col - 1) for col, row in enumerate(owner[1:], 1) if row]
    return [(col, row) for row, col in pairs] if transpose else pairs


def associate(boxes, detections, gate):
    overlap = iou_matrix(boxes, detections)
    valid = overlap >= gate
    # This penalty prefers more valid matches before minimizing 1 - IoU.
    costs = np.where(valid, 1 - overlap, max(overlap.shape) + 1)
    return [(row, col) for row, col in hungarian(costs) if valid[row, col]]


def measurement(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2, w, h], dtype=float)


class BoxKalman:
    transition = np.eye(8)
    transition[:4, 4:] = np.eye(4)
    observation = np.eye(8)[:4]
    identity = np.eye(8)

    def __init__(self, box):
        self.mean = np.r_[measurement(box), np.zeros(4)]
        scale = max(8.0, float(box[3]))
        self.covariance = np.diag(np.r_[np.full(4, (0.10 * scale)**2), np.full(4, (0.25 * scale)**2)])

    def predict(self):
        scale = max(8.0, self.mean[3])
        process = np.diag(np.r_[np.full(4, (0.04 * scale)**2), np.full(4, (0.015 * scale)**2)])
        self.mean = self.transition @ self.mean
        self.covariance = self.transition @ self.covariance @ self.transition.T + process
        self.mean[2:4] = np.maximum(self.mean[2:4], 1)
        x, y, w, h = self.mean[:4]
        return np.array([x - w / 2, y - h / 2, w, h])

    def update(self, box):
        scale = max(8.0, float(box[3]))
        noise = np.eye(4) * (0.07 * scale)**2
        h = self.observation
        innovation = measurement(box) - h @ self.mean
        cross = self.covariance @ h.T
        gain = np.linalg.solve(h @ cross + noise, cross.T).T
        self.mean += gain @ innovation
        residual = self.identity - gain @ h
        self.covariance = residual @ self.covariance @ residual.T + gain @ noise @ gain.T


@dataclass
class Track:
    identifier: int
    box: np.ndarray
    last_frame: int
    kalman: BoxKalman | None


class Tracker:
    def __init__(self, motion, gate=0.30, max_age=12):
        self.motion, self.gate, self.max_age = motion, gate, max_age
        self.tracks = []
        self.next_id = 1

    def step(self, frame, detections, *, secondary=(), matches_out=None):
        """Match primary observations first. Secondary observations cannot start tracks."""
        self.tracks = [track for track in self.tracks if frame - track.last_frame <= self.max_age + 1]
        predictions = [track.kalman.predict() if track.kalman else track.box for track in self.tracks]
        matches = associate(predictions, detections, self.gate)
        boxes = detections
        if len(secondary):
            claimed = {track_index for track_index, _ in matches}
            remaining = [index for index in range(len(predictions)) if index not in claimed]
            matches.extend((remaining[row], len(detections) + col)
                           for row, col in associate([predictions[i] for i in remaining], secondary, self.gate))
            boxes = [*detections, *secondary]
        assignments = {}
        for track_index, detection_index in matches:
            track = self.tracks[track_index]
            if matches_out is not None:
                prediction = predictions[track_index]
                matches_out[detection_index] = {
                    'association_iou': float(iou_matrix([prediction], [boxes[detection_index]])[0, 0]),
                    'reference_bbox': [float(value) for value in prediction],
                    'previous_observation_frame': track.last_frame,
                }
            track.box = boxes[detection_index]
            track.last_frame = frame
            if track.kalman:
                track.kalman.update(track.box)
            assignments[detection_index] = track.identifier
        for index, box in enumerate(detections):
            if index in assignments:
                continue
            new = Track(self.next_id, box, frame, BoxKalman(box) if self.motion else None)
            self.next_id += 1
            self.tracks.append(new)
            assignments[index] = new.identifier
        # Both variants emit only observed boxes. A prediction is used for association.
        return [(assignments[index], box) for index, box in enumerate(boxes) if index in assignments]
