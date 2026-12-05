from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from observations import Detection, public_detections, read_cache, scale_box, write_cache
from tracker import Tracker


class ObservationTest(unittest.TestCase):
    def test_mot_raster_mapping_round_trip(self):
        decoded = (6.5, 34, 11.75, 50)
        converted = scale_box(decoded, (960, 540), (1920, 1080))
        np.testing.assert_allclose(converted, (13, 68, 23.5, 100))
        self.assertEqual(scale_box(converted, (1920, 1080), (960, 540)), decoded)

    def test_public_observations_and_cache_preserve_empty_frames_and_scores(self):
        source = StringIO('1,-1,2,3,7,11,0.36,-1,-1,-1\n3,-1,4,4,0,5,0.80,-1,-1,-1\n')
        frames = public_detections(source, 3)
        self.assertEqual(frames, [[Detection((2, 3, 7, 11), 0.36)], [], []])
        with TemporaryDirectory() as work:
            output = Path(work) / 'observations.jsonl'
            write_cache(output, {'frame_count': 3}, frames, [[None, None]] * 3)
            _, decoded, _ = read_cache(output)
            self.assertEqual(frames, decoded)
            output.write_text(''.join(output.read_text().splitlines(keepends=True)[:-1]))
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                read_cache(output)

    def test_trace_reports_association_and_preserves_id_after_short_gap(self):
        for motion in (False, True):
            with self.subTest(motion=motion):
                tracker = Tracker(motion, max_age=2)
                box = np.asarray([10., 14., 16., 24.])
                trace = {}
                first = tracker.step(1, [box], matches_out=trace)
                self.assertEqual(trace, {})
                tracker.step(2, [], matches_out={})
                second = tracker.step(3, [box], matches_out=trace)
                self.assertEqual(second[0][0], first[0][0])
                self.assertEqual(trace[0]['previous_observation_frame'], 1)
                self.assertAlmostEqual(trace[0]['association_iou'], 1)
                np.testing.assert_allclose(trace[0]['reference_bbox'], box)


if __name__ == '__main__':
    unittest.main()
