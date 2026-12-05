from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tracker import Tracker


BOX = (0, 0, 10, 12)


class TwoStageTest(unittest.TestCase):
    def test_high_box_has_priority_even_if_low_is_closer(self):
        tracker = Tracker(True)
        tracker.step(1, [BOX])
        shifted = (4, 0, 10, 12)
        self.assertEqual(tracker.step(2, [shifted], secondary=[BOX]), [(1, shifted)])

    def test_low_confidence_can_continue_a_high_confidence_id(self):
        tracker = Tracker(True)
        tracker.step(1, [BOX])
        observations = {}
        self.assertEqual(tracker.step(2, [], secondary=[BOX], matches_out=observations), [(1, BOX)])
        self.assertEqual(observations[0]['previous_observation_frame'], 1)
        self.assertAlmostEqual(observations[0]['association_iou'], 1)

    def test_low_only_cannot_create_a_track(self):
        tracker = Tracker(True)
        self.assertEqual(tracker.step(1, [], secondary=[BOX]), [])
        self.assertEqual(tracker.tracks, [])
        self.assertEqual(tracker.step(2, [BOX]), [(1, BOX)])

    def test_one_detection_and_one_track_can_each_be_used_only_once(self):
        tracker = Tracker(True)
        other = (2, 0, 10, 12)
        tracker.step(1, [BOX, other])
        self.assertEqual(tracker.step(2, [], secondary=[BOX]), [(1, BOX)])
        tracker = Tracker(True)
        tracker.step(1, [BOX])
        self.assertEqual(tracker.step(2, [], secondary=[BOX, other]), [(1, BOX)])

    def test_low_confidence_cannot_revive_an_expired_track(self):
        tracker = Tracker(True, max_age=2)
        tracker.step(1, [BOX])
        tracker.step(2, [])
        tracker.step(3, [])
        self.assertEqual(tracker.step(4, [], secondary=[BOX]), [(1, BOX)])
        for frame in (5, 6, 7):
            tracker.step(frame, [])
        self.assertEqual(tracker.step(8, [], secondary=[BOX]), [])
        self.assertEqual(tracker.step(9, [BOX]), [(2, BOX)])

    @unittest.skipUnless(find_spec('cv2') is not None, 'requires the video environment')
    def test_old_public_box_cli_and_two_stage_cache_reuse(self):
        import cv2
        import numpy as np

        script = Path(__file__).resolve().parents[1] / 'perception.py'
        with TemporaryDirectory() as work:
            directory = Path(work)
            images = directory / 'images'
            images.mkdir()
            ok, encoded = cv2.imencode('.png', np.zeros((32, 32, 3), dtype=np.uint8))
            self.assertTrue(ok)
            for index in range(1, 4):
                (images / f'{index}.png').write_bytes(encoded.tobytes())
            source = directory / 'public.txt'
            source.write_text('1,-1,0,0,10,12,0.8\n2,-1,0,0,10,12,0.2\n3,-1,0,0,10,12,0.8\n')
            base = [sys.executable, str(script), '--source', str(images), '--threshold', '0.32', '--no-replay']
            legacy, staged = directory / 'old', directory / 'staged'
            subprocess.run([*base, '--public-detections', str(source), '--output', str(legacy)],
                           check=True, capture_output=True, text=True)
            subprocess.run([*base, '--cache', str(legacy / 'detections.jsonl'), '--output', str(staged),
                            '--association', 'kalman_two_stage', '--low-threshold', '0.12'],
                           check=True, capture_output=True, text=True)
            self.assertFalse((legacy / 'matches.jsonl').exists())
            original = [json.loads(line)['tracks'] for line in (legacy / 'tracks.jsonl').read_text().splitlines()]
            self.assertEqual(original[1], [])
            self.assertEqual(original[0][0]['track_id'], original[2][0]['track_id'])
            trace = [json.loads(line)['tracks'][0] for line in (staged / 'matches.jsonl').read_text().splitlines()]
            self.assertEqual([row['stage'] for row in trace], ['birth', 'low', 'high'])
            self.assertEqual([row['track_id'] for row in trace], [1, 1, 1])
            self.assertEqual(trace[1]['state'], 'continued')
            self.assertAlmostEqual(trace[1]['association_iou'], 1)


if __name__ == '__main__':
    unittest.main()
