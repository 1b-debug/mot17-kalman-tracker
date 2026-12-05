"""A common detection transport for image/video ONNX output and MOT public rows."""

from dataclasses import dataclass
from hashlib import file_digest as digest_stream, sha256
import json
from math import isfinite


FORMAT = 'pedestrian-xywh-v1'


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]
    score: float

    def __post_init__(self):
        if (len(self.bbox) != 4 or not all(map(isfinite, (*self.bbox, self.score)))
                or min(self.bbox[2:]) <= 0):
            raise ValueError('Detection requires finite coordinates, score and positive extent')


def scale_box(box, source, target):
    """Map an xywh rectangle between two pixel rasters of the same image."""
    if min(*source, *target) <= 0:
        raise ValueError('Raster dimensions must be positive')
    sx, sy = target[0] / source[0], target[1] / source[1]
    return tuple(value * scale for value, scale in zip(box, (sx, sy, sx, sy)))


def public_detections(lines, frame_count):
    by_frame = [[] for _ in range(frame_count)]
    for line in lines:
        if not line.strip():
            continue
        frame, _, x, y, w, h, score, *_ = map(float, line.split(','))
        if frame == int(frame) and 1 <= frame <= frame_count and min(w, h) > 0:
            by_frame[int(frame) - 1].append(Detection((x, y, w, h), score))
    return by_frame


def file_digest(path):
    with path.open('rb') as stream:
        return digest_stream(stream, 'sha256').hexdigest()


def ordered_inputs_digest(paths):
    digest = sha256()
    for path in paths:
        digest.update(path.name.encode('utf-8') + b'\0' + bytes.fromhex(file_digest(path)))
    return digest.hexdigest()


def write_cache(path, metadata, frames, times):
    if not len(frames) == len(times) == metadata['frame_count']:
        raise ValueError('Cache metadata, timings and decoded frame counts differ')
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + '.part')
    with staging.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps({'schema': FORMAT, **metadata}, allow_nan=False) + '\n')
        for index, (boxes, timing) in enumerate(zip(frames, times), 1):
            stream.write(json.dumps({'frame': index, 'detections': [[*box.bbox, box.score] for box in boxes],
                                     'timing_ms': timing}, allow_nan=False, separators=(',', ':')) + '\n')
    staging.replace(path)


def read_cache(path):
    with path.open(encoding='utf-8') as stream:
        header = json.loads(stream.readline())
        if header.get('schema') != FORMAT:
            raise ValueError(f'Unsupported detection cache format in {path.name}')
        frames, times = [], []
        for index, line in enumerate(stream, 1):
            row = json.loads(line)
            if row['frame'] != index:
                raise ValueError(f'Non-consecutive frame indexes in {path.name}')
            frames.append([Detection(tuple(box[:4]), box[4]) for box in row['detections']])
            times.append(row['timing_ms'])
    if len(frames) != header['frame_count']:
        raise ValueError(f'Incomplete detection cache {path.name}')
    return header, frames, times
