"""Track the same MOT17 detections with and without Kalman prediction."""

from argparse import ArgumentParser
from collections import defaultdict, deque
from configparser import ConfigParser
import hashlib
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import trackeval

from prepare_data import SEQUENCES
from tracker import Tracker, associate, iou_matrix


VARIANTS = {'last_box': False, 'kalman': True}
MATCH_IOU = 0.30
MAX_AGE = 12


def load_rows(file):
    by_frame = defaultdict(list)
    for row in np.loadtxt(file, delimiter=',', ndmin=2):
        by_frame[int(row[0])].append(row)
    return by_frame


def metadata(folder, sequence):
    parser = ConfigParser()
    if not parser.read(folder / 'train' / sequence / 'seqinfo.ini'):
        raise FileNotFoundError(f'Missing MOT17 labels for {sequence}')
    return {name: parser.getint('Sequence', name) for name in ('seqLength', 'frameRate', 'imWidth', 'imHeight')}


def track_sequence(detections, length, threshold):
    runs = {}
    for name, motion in VARIANTS.items():
        tracker = Tracker(motion, gate=MATCH_IOU, max_age=MAX_AGE)
        runs[name] = {}
        for frame in range(1, length + 1):
            boxes = [row[2:6] for row in detections[frame] if row[6] >= threshold and min(row[4:6]) > 0]
            runs[name][frame] = tracker.step(frame, boxes)
    return runs


def save_predictions(runs, sequence, output):
    for variant, by_frame in runs.items():
        directory = output / 'tracks' / variant / 'data'
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f'{sequence}.txt').open('w', encoding='utf-8') as stream:
            for frame, detections in by_frame.items():
                for identifier, box in detections:
                    rectangle = ','.join(f'{value:.6f}' for value in box)
                    stream.write(f'{frame},{identifier},{rectangle},1,-1,-1,-1\n')


def metrics(gt, output, lengths, *, include_hota=False, variants=VARIANTS, include_counts=False,
            include_fragments=False):
    configuration = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    configuration.update({
        'GT_FOLDER': str(gt), 'TRACKERS_FOLDER': str(output / 'tracks'),
        'SKIP_SPLIT_FOL': True, 'SEQ_INFO': lengths, 'BENCHMARK': 'MOT17',
        'TRACKERS_TO_EVAL': list(variants), 'PRINT_CONFIG': False,
    })
    dataset = trackeval.datasets.MotChallenge2DBox(configuration)
    settings = trackeval.Evaluator.get_default_eval_config()
    settings.update({
        'PRINT_CONFIG': False, 'PRINT_RESULTS': False, 'TIME_PROGRESS': False,
        'OUTPUT_SUMMARY': False, 'OUTPUT_DETAILED': False, 'PLOT_CURVES': False,
    })
    evaluator = trackeval.Evaluator(settings)
    calculators = [trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    if include_hota:
        calculators.append(trackeval.metrics.HOTA())
    scores, _ = evaluator.evaluate([dataset], calculators)
    summary = {}
    for variant, sequences in scores[dataset.get_name()].items():
        summary[variant] = {}
        for sequence, result in sequences.items():
            value = result['pedestrian']
            summary[variant][sequence] = {
                'IDF1': float(value['Identity']['IDF1']), 'IDSW': int(value['CLEAR']['IDSW']),
            }
            if include_hota:
                summary[variant][sequence].update({key: float(np.mean(value['HOTA'][key]))
                                                   for key in ('HOTA', 'DetA', 'AssA', 'LocA')})
            if include_counts:
                summary[variant][sequence].update({key: int(value['CLEAR'][f'CLR_{key}']) for key in ('FP', 'FN')})
            if include_fragments:
                summary[variant][sequence]['Frag'] = int(value['CLEAR']['Frag'])
    return summary


def select_case(gt, runs, length):
    """Find a Kalman ID switch with measured crowding or low visibility."""
    last = {}
    candidates = []
    for frame in range(1, length + 1):
        targets = [row for row in gt[frame] if row[6] > 0 and row[7] == 1]
        boxes = [row[2:6] for row in targets]
        ids = {}
        for variant, history in runs.items():
            tracks = history[frame]
            pairs = associate(boxes, [box for _, box in tracks], 0.50)
            ids[variant] = {row: tracks[column][0] for row, column in pairs}
        for row, track_id in ids['kalman'].items():
            target = targets[row]
            gt_id = int(target[1])
            other_boxes = boxes[:row] + boxes[row + 1:]
            overlap = float(iou_matrix([target[2:6]], other_boxes).max(initial=0))
            current = {'frame': frame, 'kalman_id': track_id, 'last_box_id': ids['last_box'].get(row),
                       'visibility': float(target[8]), 'overlap_with_other_gt': overlap, 'bbox': target[2:6].tolist()}
            before = last.get(gt_id)
            if before and before['kalman_id'] != track_id:
                visibility = min(before['visibility'], current['visibility'])
                overlap = max(before['overlap_with_other_gt'], overlap)
                priority = (visibility < 0.65 or overlap > 0.20, max(1 - visibility, overlap), -frame)
                candidates.append((priority, {'gt_id': gt_id, 'before': before, 'after': current}))
            last[gt_id] = current
    return max(candidates, key=lambda case: case[0])[1] if candidates else None


def color(identifier):
    return tuple(65 + (identifier * multiplier) % 170 for multiplier in (83, 131, 61))


def draw_panel(image, tracks, trails, title, image_width, image_height):
    height, width = image.shape[:2]
    scale = np.array([width / image_width, height / image_height])
    for identifier, box in tracks:
        first, second = np.rint(scale * box[:2]).astype(int), np.rint(scale * (box[:2] + box[2:])).astype(int)
        trace = trails[identifier]
        trace.append((int((first[0] + second[0]) / 2), int(second[1])))
        ink = color(identifier)
        if len(trace) > 1:
            cv2.polylines(image, [np.asarray(trace, dtype=np.int32)], False, ink, 2)
        cv2.rectangle(image, tuple(first), tuple(second), ink, 2)
        cv2.putText(image, str(identifier), (int(first[0]), max(27, int(first[1]) - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, ink, 2, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (width, 22), (21, 33, 44), -1)
    cv2.putText(image, title, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 247, 250), 1, cv2.LINE_AA)
    return image


def render(source, target, runs, info, length, case):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError(f'Cannot open official sequence video {source}')
    count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if count != info['seqLength'] or abs(fps - info['frameRate']) > 0.1:
        capture.release()
        raise ValueError(f'Video alignment mismatch for {source.name}: {count} frames at {fps} fps')
    width = 640
    height = round(info['imHeight'] * width / info['imWidth'] / 2) * 2
    writer = imageio_ffmpeg.write_frames(str(target), (width * 2, height), fps=fps,
                                        codec='libx264', pix_fmt_out='yuv420p', macro_block_size=2)
    writer.send(None)
    trails = {name: defaultdict(lambda: deque(maxlen=20)) for name in VARIANTS}
    case_frames = {case[key]['frame'] for key in ('before', 'after')} if case else set()
    try:
        for frame in range(1, length + 1):
            success, image = capture.read()
            if not success:
                raise ValueError(f'Unexpected end at frame {frame} of {source.name}')
            resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            panels = [draw_panel(resized.copy(), runs[name][frame], trails[name], f'{name} | frame {frame}',
                                 info['imWidth'], info['imHeight']) for name in VARIANTS]
            paired = np.hstack(panels)
            if frame in case_frames:
                cv2.imencode('.jpg', paired)[1].tofile(target.with_name(f'{target.stem}-case-{frame:04}.jpg'))
            writer.send(cv2.cvtColor(paired, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()
        capture.release()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--limit', type=int, help='Limit each sequence for a smoke run')
    parser.add_argument('--min-score', type=float, default=0.50)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gt_dir = args.data / 'train' if args.limit is None else args.output / 'gt'
    lengths, sources, track_runs = {}, {}, {}
    for sequence in SEQUENCES:
        root = args.data / 'train' / sequence
        info = metadata(args.data, sequence)
        length = min(info['seqLength'], args.limit) if args.limit else info['seqLength']
        lengths[sequence] = length
        detection_file = root / 'det/det.txt'
        ground_truth = load_rows(root / 'gt/gt.txt')
        if args.limit:
            trimmed = gt_dir / sequence / 'gt/gt.txt'
            trimmed.parent.mkdir(parents=True, exist_ok=True)
            lines = (root / 'gt/gt.txt').read_text().splitlines()
            trimmed.write_text('\n'.join(line for line in lines if int(line.split(',')[0]) <= length) + '\n')
        detections = load_rows(detection_file)
        runs = track_sequence(detections, length, args.min_score)
        track_runs[sequence] = runs
        save_predictions(runs, sequence, args.output)
        case = select_case(ground_truth, runs, length)
        sources[sequence] = {
            'frames': length, 'fps': info['frameRate'],
            'detections_sha256': hashlib.sha256(detection_file.read_bytes()).hexdigest(),
            'detections_used': sum(len(items) for items in runs['last_box'].values()),
            'switch_case': case,
        }
    report = {
        'score_threshold': args.min_score, 'association_iou': MATCH_IOU, 'max_missing_frames': MAX_AGE,
        'sequences': sources, 'scores': metrics(gt_dir, args.output, lengths),
    }
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    if not args.no_video:
        directory = args.output / 'videos'
        directory.mkdir(exist_ok=True)
        for sequence, details in sources.items():
            info = metadata(args.data, sequence)
            render(args.data / f'{sequence}-raw.mp4', directory / f'{sequence}.mp4',
                   track_runs[sequence], info, details['frames'], details['switch_case'])


if __name__ == '__main__':
    main()
