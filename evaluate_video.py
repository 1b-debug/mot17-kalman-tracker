"""Freeze thresholds on development MOT17 sequences, then run the 2 x 2 comparison."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from observations import file_digest
from perception import DEFAULT_DETECTOR, FrameSource, associate_frames, cache_detections
from run_tracking import VARIANTS, load_rows, metadata, metrics, save_predictions
from tracker import associate
from video_cases import find_cases


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + '.part')
    staging.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    staging.replace(path)


def dataset(args, protocol, sequences, model):
    cache, weights = {}, args.detector_project / protocol['detectors'][model]
    for sequence in sequences:
        info = metadata(args.data, sequence)
        reference = info['imWidth'], info['imHeight']
        source = FrameSource(args.data / f'{sequence}-raw.mp4')
        if (source.frame_count != info['seqLength'] or abs(source.fps - info['frameRate']) > 0.1
                or source.size[0] * reference[1] != source.size[1] * reference[0]):
            raise ValueError(f'Sequence video and annotation raster are not aligned: {sequence}')
        path = args.output / 'cache' / model / sequence / 'detections.jsonl'
        header, frames, timings = cache_detections(source, reference, path, args.detector_project, weights,
                                                    protocol['input_size'], protocol['provider'])
        cache[sequence] = (header, frames, timings, file_digest(path))
    return cache


def choose_detection_threshold(caches, truth, candidates):
    scores = []
    for threshold in candidates:
        tp = positives = predicted = 0
        for sequence, (_, frames, _, _) in caches.items():
            for index, frame in enumerate(frames, 1):
                targets = [row[2:6] for row in truth[sequence][index] if row[6] > 0 and row[7] == 1]
                observed = [item.bbox for item in frame if item.score >= threshold]
                tp += len(associate(targets, observed, 0.50))
                positives += len(targets)
                predicted += len(observed)
        scores.append({'threshold': threshold, 'TP': tp, 'FP': predicted - tp, 'FN': positives - tp,
                       'F1': 2 * tp / (positives + predicted) if positives + predicted else 0.0})
    return max(scores, key=lambda row: (row['F1'], row['threshold']))['threshold'], scores


def score(args, cache, detector, label, threshold, gate, max_age):
    destination = args.output / 'raw' / label / detector
    lengths, taken, inference, decode = {}, {}, [], []
    by_variant = {variant: [] for variant in VARIANTS}
    for sequence, (header, detections, time_values, digest) in cache.items():
        histories, geometry = {}, None
        frame_timing = np.asarray(time_values)
        decode.extend(frame_timing[:, 0].tolist())
        inference.extend(frame_timing[:, 1].tolist())
        for variant, motion in VARIANTS.items():
            runs, association_ms = associate_frames(detections, motion, threshold, gate, max_age)
            by_variant[variant].extend(association_ms)
            output_geometry = [[(item['bbox'], item['score']) for item in items] for items in runs]
            if geometry is not None and geometry != output_geometry:
                raise AssertionError('Associators must use the same observation stream')
            geometry = output_geometry
            histories[variant] = {i: [(entry['track_id'], entry['bbox']) for entry in items]
                                  for i, items in enumerate(runs, 1)}
        lengths[sequence] = len(detections)
        taken[sequence] = {'frames': len(detections), 'accepted_detections': sum(map(len, geometry)),
                           'video_and_model': header, 'cache_sha256': digest,
                           'ground_truth_sha256': file_digest(args.data / 'train' / sequence / 'gt/gt.txt')}
        save_predictions(histories, sequence, destination)
    values = metrics(args.data / 'train', destination, lengths, include_hota=True)
    elapsed = {}
    for variant, association_times in by_variant.items():
        stages = {'decode': decode, 'detector': inference, 'association': association_times,
                  'pipeline': np.asarray(decode) + np.asarray(inference) + np.asarray(association_times)}
        elapsed[variant] = {key: {'mean_ms': float(np.mean(data)), 'median_ms': float(np.median(data)),
                                   'p95_ms': float(np.percentile(data, 95)), 'total_seconds': float(np.sum(data) / 1000)}
                            for key, data in stages.items()}
    return {'scores': values, 'inputs': taken, 'stage_timing': elapsed}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--detector-project', type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument('--protocol', type=Path, default=Path('experiments/video_perception.json'))
    parser.add_argument('--output', type=Path, default=Path('results/video-perception'))
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_bytes())
    development, evaluation = protocol['development'], protocol['evaluation']
    if set(development) & set(evaluation):
        parser.error('Development and evaluation sequences must be disjoint')
    names = list(protocol['detectors'])
    max_age = protocol['max_age_frames']
    dev_cache = {name: dataset(args, protocol, development, name) for name in names}
    dev_truth = {seq: load_rows(args.data / 'train' / seq / 'gt/gt.txt') for seq in development}
    thresholds, detection_sweeps = {}, {}
    for name, cache in dev_cache.items():
        thresholds[name], detection_sweeps[name] = choose_detection_threshold(
            cache, dev_truth, protocol['detection_threshold_candidates'])
    gates = []
    for gate in protocol['association_iou_candidates']:
        values = {name: score(args, dev_cache[name], name, f'dev-gate-{gate:g}', thresholds[name], gate, max_age)
                  for name in names}
        aggregate = [r['scores'][variant]['COMBINED_SEQ']['HOTA'] for r in values.values() for variant in VARIANTS]
        gates.append({'gate': gate, 'mean_joint_HOTA': float(np.mean(aggregate)),
                      'results': {name: r['scores'] for name, r in values.items()}})
    selected_gate = max(gates, key=lambda row: (row['mean_joint_HOTA'], row['gate']))['gate']
    selection = {'development_sequences': development, 'score_thresholds': thresholds,
                 'score_sweeps': detection_sweeps, 'association_iou': selected_gate,
                 'association_iou_sweeps': gates, 'max_age_frames': max_age}
    write_json(args.output / 'selection.json', selection)
    print(f'Frozen on development: {thresholds}, association IoU {selected_gate:g}', flush=True)

    report = {'protocol': protocol, 'thresholds': thresholds, 'association_iou': selected_gate,
              'timing_scope': {
                  'decode': 'sequential video read and decode',
                  'detector': 'letterbox, ONNX forward, NMS and mapping into annotation pixels',
                  'association': 'score filtering, box preparation, prediction, matching and identity update',
                  'pipeline': 'per-frame sum of measured stages, excluding cache IO, drawing, setup and warmup',
              }, 'evaluation': {}, 'cases': {}}
    for name in names:
        cache = dataset(args, protocol, evaluation, name)
        report['evaluation'][name] = score(args, cache, name, 'evaluation', thresholds[name], selected_gate, max_age)
        for sequence in evaluation:
            if len(report['cases']) == 2:
                break
            gt = load_rows(args.data / 'train' / sequence / 'gt/gt.txt')
            detections = cache[sequence][1]
            for variant, motion in VARIANTS.items():
                history, _ = associate_frames(detections, motion, thresholds[name], selected_gate, max_age, trace=True)
                cases = find_cases(gt, detections, history, thresholds[name], max_age)
                for kind, case in cases.items():
                    if case and kind not in report['cases']:
                        report['cases'][kind] = {'sequence': sequence, 'detector': name, 'association': variant,
                                                  'ground_truth_match_iou': 0.50, **case}
        write_json(args.output / 'metrics.json', report)
        print(f'Evaluated {name} on {len(evaluation)} sequences', flush=True)


if __name__ == '__main__':
    main()
