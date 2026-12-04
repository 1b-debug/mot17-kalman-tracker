from itertools import permutations
import unittest

import numpy as np

from tracker import Tracker, associate, hungarian, iou_matrix


class TrackerTest(unittest.TestCase):
    def test_iou_handles_partial_overlap_empty_and_degenerate_boxes(self):
        np.testing.assert_allclose(iou_matrix([(0, 0, 10, 10)], [(5, 0, 10, 10), (40, 0, 2, 2)]),
                                   [[1 / 3, 0]])
        self.assertEqual(iou_matrix([], [(0, 0, 10, 10)]).shape, (0, 1))
        self.assertEqual(iou_matrix([(0, 0, 0, 0)], [(0, 0, 0, 0)])[0, 0], 0)

    def test_rectangular_assignment_matches_optimum(self):
        matrix = np.asarray([[7, 1, 4], [2, 5, 8]])
        expected = min(sum(matrix[row, col] for row, col in enumerate(cols)) for cols in permutations(range(3), 2))
        for cost in (matrix, matrix.T):
            matches = hungarian(cost)
            self.assertEqual(len(matches), 2)
            self.assertEqual(sum(cost[row, col] for row, col in matches), expected)
        boxes = [(0, 0, 10, 10), (30, 0, 10, 10)]
        self.assertEqual(associate(boxes, [(30, 0, 10, 10), (7, 0, 10, 10)], 0.30), [(1, 0)])

    def test_short_gap_preserves_id_expiry_creates_new_id(self):
        box = np.array([0, 0, 10, 14], dtype=float)
        for predict in (False, True):
            with self.subTest(predict=predict):
                tracker = Tracker(predict, max_age=2)
                self.assertEqual(tracker.step(1, [box])[0][0], 1)
                for frame in (2, 3):
                    self.assertEqual(tracker.step(frame, []), [])
                self.assertEqual(tracker.step(4, [box])[0][0], 1)
                for frame in (5, 6, 7):
                    self.assertEqual(tracker.step(frame, []), [])
                self.assertEqual(tracker.step(8, [box])[0][0], 2)


if __name__ == '__main__':
    unittest.main()
