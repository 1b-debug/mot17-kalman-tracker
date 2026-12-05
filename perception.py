"""Read frames, cache pedestrian detections, and produce tracks and a local video."""

from argparse import ArgumentParser
from collections import defaultdict, deque
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import platform
import re
from time import perf_counter

import cv2
import numpy as np

from observations import Detection, file_digest, ordered_inputs_digest, public_detections, read_cache, scale_box, write_cache
from tracker import Tracker


ROOT = Path(__file__).resolve().parent
DEFAULT_DETECTOR = ROOT.parent / 'coco2017'
WARMUP = 12
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


class FrameSource:
    def __init__(self, path, fps=30.0, limit=None):
        self.path = path
        self.files = None
        if path.is_dir():
            def frame_key(file):
                return [int(piece) if piece.isdigit() else piece.casefold()
                        for piece in re.split(r'(\d+)', file.name)]

            self.files = sorted((file for file in path.iterdir() if file.suffix.lower() in IMAGE_SUFFIXES),
                                key=frame_key)
            if not self.files:
                raise ValueError('The image directory is empty')
            self.source_frame_count = len(self.files)
            height, width = self.read_image(self.files[0]).shape[:2]
            self.fps = fps
        else:
            capture = self.open_video()
            try:
                width, height, self.source_frame_count = [round(capture.get(prop)) for prop in
                    (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)]
                self.fps = capture.get(cv2.CAP_PROP_FPS)
            finally:
                capture.release()
        self.size = width, height
        self.frame_count = min(self.source_frame_count, limit) if limit is not None else self.source_frame_count
        if min(*self.size, self.frame_count, self.fps) <= 0:
            raise ValueError('Expected known image dimensions, frame count and positive FPS')

    def open_video(self):
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            capture.release()
            raise OSError(f'Cannot open video {self.path}')
        return capture

    @staticmethod
    def read_image(path):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot decode {path.name}')
        return image

    def signature(self):
        return ordered_inputs_digest(self.files[:self.frame_count]) if self.files else file_digest(self.path)

    def frames(self):
        capture = None if self.files else self.open_video()
        try:
            for index in range(self.frame_count):
                begin = perf_counter()
                if self.files:
                    frame = self.read_image(self.files[index])
                else:
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f'Unexpected end of video at frame {index + 1}')
                elapsed = (perf_counter() - begin) * 1_000
                if frame.shape[:2][::-1] != self.size:
                    raise ValueError(f'Raster size changed at frame {index + 1}')
                yield frame, elapsed
        finally:
            if capture is not None:
                capture.release()


def detector_module(project):
    source = project / 'detector.py'
    if not source.is_file():
        raise FileNotFoundError(f'Clone the COCO project and point --detector-project to it: {source}')
    spec = spec_from_file_location('portfolio_coco_detector', source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_metadata(source, reference):
    return {'source': source.path.name, 'source_sha256': source.signature(), 'decoded_size': list(source.size),
            'reference_size': list(reference), 'frame_count': source.frame_count, 'fps': source.fps}


def cache_detections(source, reference, cache, project, weights, size, device, public=None):
    metadata = source_metadata(source, reference)
    if weights:
        metadata.update({'origin': 'onnx', 'weights_sha256': file_digest(weights), 'imgsz': size, 'device': device,
                         'detector_code_sha256': file_digest(project / 'detector.py'), 'warmup': WARMUP})
    elif public:
        metadata.update({'origin': 'public', 'public_rows_sha256': file_digest(public), 'warmup': 0})

    if cache.is_file():
        header, frames, timings = read_cache(cache)
        if any(header.get(key) != value for key, value in metadata.items()):
            raise ValueError('Existing cache does not match this input, model or resolution')
        return header, frames, timings
    if not (weights or public):
        raise FileNotFoundError(f'A detection source or existing cache is required: {cache}')

    cv2.setNumThreads(1)
    start = perf_counter()
    if public:
        with public.open(encoding='utf-8') as stream:
            frames = public_detections(stream, source.frame_count)
        timings = [[None, None] for _ in frames]
    else:
        module = detector_module(project)
        model = module.Detector(weights, size, device)
        people = [i for i, name in model.names.items() if name == 'person']
        if len(people) != 1:
            raise ValueError('Expected a detector with one person category')
        person = people[0]
        from onnxruntime import __version__ as ort_version
        metadata.update({'provider': model.provider, 'onnxruntime': ort_version, 'opencv': cv2.__version__,
                         'processor': platform.processor(), 'ort_intra_threads': 4,
                         'confidence_floor': module.CONFIDENCE, 'nms_iou': module.NMS_IOU,
                         'maximum_detections': module.MAX_DETECTIONS})
        frames, timings = [], []
        for index, (image, decode_ms) in enumerate(source.frames(), 1):
            if index == 1:
                for _ in range(WARMUP):
                    model.predict(image)
            before = perf_counter()
            boxes = model.predict(image)
            detections = [Detection(scale_box(module.xyxy_to_xywh(*box[:4]), source.size, reference), box[4])
                          for box in boxes if int(box[5]) == person and box[2] > box[0] and box[3] > box[1]]
            timings.append([decode_ms, (perf_counter() - before) * 1_000])
            frames.append(detections)
            if index % 250 == 0 or index == source.frame_count:
                print(f'{source.path.name}: detected {index}/{source.frame_count}', flush=True)
    metadata['cache_build_wall_seconds'] = perf_counter() - start
    write_cache(cache, metadata, frames, timings)
    return metadata, frames, timings


def associate_frames(detections, motion, threshold, gate, max_age, *, trace=False, low_threshold=None):
    tracker = Tracker(motion, gate=gate, max_age=max_age)
    history, timings = [], []
    for frame, boxes in enumerate(detections, 1):
        begin = perf_counter()
        selected = [box for box in boxes if box.score >= threshold]
        low = ([] if low_threshold is None else
               [box for box in boxes if low_threshold <= box.score < threshold])
        primary = [np.asarray(box.bbox) for box in selected]
        secondary = [np.asarray(box.bbox) for box in low]
        match_details = {} if trace else None
        tracks = tracker.step(frame, primary, secondary=secondary, matches_out=match_details)
        timings.append((perf_counter() - begin) * 1_000)
        # A low-score box can be rejected and two distinct detections can have identical geometry.
        if low:
            indices = {id(box): index for index, box in enumerate(primary + secondary)}
            selected.extend(low)
            emitted = [indices[id(box)] for _, box in tracks]
        else:
            emitted = range(len(selected))
        observations = []
        for i, (track_id, bbox) in zip(emitted, tracks, strict=True):
            det = selected[i]
            if not np.array_equal(bbox, det.bbox):
                raise AssertionError('The tracker must emit the original observation geometry')
            entry = {'track_id': track_id, 'bbox': det.bbox, 'score': det.score}
            if trace:
                entry['match'] = match_details.get(i)
            observations.append(entry)
        history.append(observations)
    return history, timings


def observation_event(item, frame, high_threshold, two_stage):
    match = item['match']
    band = 'high' if item['score'] >= high_threshold else 'low'
    if match is None:
        stage, state = 'birth', 'created'
    else:
        stage = band if two_stage else 'single'
        state = 'continued' if match['previous_observation_frame'] == frame - 1 else 'reacquired'
    return {**item, 'stage': stage, 'band': band, 'state': state,
            'association_iou': match['association_iou'] if match else None}


def write_match_log(path, history, high_threshold, two_stage):
    rows = [[observation_event(item, frame, high_threshold, two_stage) for item in items]
            for frame, items in enumerate(history, 1)]
    write_tracks(path, rows)


def write_tracks(path, tracks):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for index, frame in enumerate(tracks, 1):
            stream.write(json.dumps({'frame': index, 'tracks': frame}, separators=(',', ':'), allow_nan=False) + '\n')


def render_replay(source, reference, history, output):
    import imageio_ffmpeg
    from run_tracking import draw_panel

    width = min(960, source.size[0]) // 2 * 2
    height = round(source.size[1] * width / source.size[0] / 2) * 2
    writer = imageio_ffmpeg.write_frames(str(output), (width, height), fps=source.fps,
                                        codec='libx264', pix_fmt_out='yuv420p', macro_block_size=2)
    writer.send(None)
    trails = defaultdict(lambda: deque(maxlen=20))
    try:
        for index, ((frame, _), tracks) in enumerate(zip(source.frames(), history, strict=True), 1):
            panel = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            boxes = [(entry['track_id'], np.asarray(entry['bbox'])) for entry in tracks]
            draw_panel(panel, boxes, trails, f'Frame {index} / {len(history)}', *reference)
            writer.send(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--detector-project', type=Path, default=DEFAULT_DETECTOR)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--weights', type=Path)
    group.add_argument('--public-detections', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', choices=('cpu', 'dml'), default='cpu')
    parser.add_argument('--association', choices=('last_box', 'kalman', 'kalman_two_stage'), default='kalman')
    parser.add_argument('--threshold', type=float, default=0.25)
    parser.add_argument('--low-threshold', type=float, help='Secondary score floor for kalman_two_stage')
    parser.add_argument('--gate', type=float, default=0.30)
    parser.add_argument('--max-age', type=int, default=12)
    parser.add_argument('--reference-size', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--fps', type=float, default=30.0, help='Playback FPS of an image directory')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--cache-only', action='store_true')
    parser.add_argument('--no-replay', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.gate <= 1 or not 0 <= args.threshold <= 1 or args.max_age < 0:
        parser.error('IoU and threshold must be in [0,1] and maximum age nonnegative')
    two_stage = args.association == 'kalman_two_stage'
    if two_stage and (args.low_threshold is None or not 0 <= args.low_threshold < args.threshold):
        parser.error('Two-stage association needs 0 <= --low-threshold < --threshold')
    if not two_stage and args.low_threshold is not None:
        parser.error('--low-threshold requires --association kalman_two_stage')
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error('Input size must be a positive multiple of 32')
    source = FrameSource(args.source, args.fps, args.limit)
    reference = args.reference_size or source.size
    if min(reference) <= 0:
        parser.error('Reference dimensions must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.cache or args.output / 'detections.jsonl'
    begin = perf_counter()
    metadata, detections, timing = cache_detections(source, reference, cache, args.detector_project, args.weights,
                                                    args.imgsz, args.device, args.public_detections)
    if args.cache_only:
        return
    if two_stage and args.low_threshold < metadata.get('confidence_floor', 0):
        parser.error('The cache does not retain boxes at the requested low threshold')
    histories, association_ms = associate_frames(detections, args.association != 'last_box', args.threshold,
                                                  args.gate, args.max_age, trace=True,
                                                  low_threshold=args.low_threshold)
    write_tracks(args.output / 'tracks.jsonl', histories)
    if two_stage:
        write_match_log(args.output / 'matches.jsonl', histories, args.threshold, two_stage)
    wall = perf_counter() - begin
    replay_seconds = None
    if not args.no_replay:
        begin = perf_counter()
        render_replay(source, reference, histories, args.output / 'replay.mp4')
        replay_seconds = perf_counter() - begin
    summary = {**metadata, 'association': args.association, 'threshold': args.threshold,
               'association_gate': args.gate, 'max_age_frames': args.max_age,
               'detections_cached': sum(map(len, detections)), 'tracks_emitted': sum(map(len, histories)),
               'detection_cache_sha256': file_digest(cache), 'pipeline_wall_seconds_without_video_render': wall,
               'median_association_ms': float(np.median(association_ms)), 'replay_seconds': replay_seconds}
    if two_stage:
        summary['low_threshold'] = args.low_threshold
    (args.output / 'run.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f"Wrote {source.frame_count} frames to {args.output}", flush=True)


if __name__ == '__main__':
    main()
