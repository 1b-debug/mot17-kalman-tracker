"""Select a low-score floor on MOT17 development videos, then compare three policies."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from evaluate_video import write_json
from observations import file_digest
from perception import DEFAULT_DETECTOR, FrameSource, associate_frames, cache_detections
from run_tracking import metadata, metrics, save_predictions


POLICIES = ('A_high_only', 'B_lower_threshold', 'C_two_stage')
MATCHED_SCORES = ('IDF1', 'IDSW', 'HOTA', 'DetA', 'AssA', 'LocA')
SCORE_BINS = (.001, .05, .08, .10, .12, .16, .20, .24, .26, .28, .32, 1.00001)


def load_inputs(args, sequences, input_size, lowest):
    caches, manifests = {}, {}
    for name in sequences:
        labels = metadata(args.data, name)
        source = FrameSource(args.data / f'{name}-raw.mp4')
        reference = labels['imWidth'], labels['imHeight']
        if (source.frame_count != labels['seqLength'] or abs(source.fps - labels['frameRate']) > .1
                or source.size[0] * reference[1] != source.size[1] * reference[0]):
            raise ValueError(f'Video and label raster are not aligned: {name}')
        path = args.cache / name / 'detections.jsonl'
        prior_cache = path.is_file()
        if not prior_cache:
            path = args.output / 'cache' / name / 'detections.jsonl'
        header, frames, _ = cache_detections(source, reference, path, args.detector_project,
                                              args.weights, input_size, 'cpu')
        if header['confidence_floor'] > lowest:
            raise ValueError(f'Cache for {name} excludes part of the requested low score interval')
        if header['nms_iou'] != .70 or header['maximum_detections'] != 300:
            raise ValueError(f'Unexpected detector NMS or maximum-box settings: {name}')
        detections = sum(map(len, frames))
        labels_path = args.data / 'train' / name
        manifests[name] = {'header': header, 'cache_sha256': file_digest(path), 'detections': detections,
                           'cache_location': 'shared input cache' if prior_cache else 'run output cache',
                           'labels_sha256': file_digest(labels_path / 'gt/gt.txt'),
                           'seqinfo_sha256': file_digest(labels_path / 'seqinfo.ini')}
        caches[name] = frames
    return caches, manifests


def track(frames, protocol, policy, low, *, trace=False):
    high = protocol['high_threshold']
    return associate_frames(frames, True, low if policy == 'B_lower_threshold' else high,
                            protocol['association_iou'], protocol['max_age_frames'], trace=trace,
                            low_threshold=low if policy == 'C_two_stage' else None)


def stats(times):
    return {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95))}


def low_outcomes(history, high):
    seen, linked, started = set(), 0, 0
    for frame in history:
        for item in frame:
            identifier = item['track_id']
            if item['score'] < high:
                linked += identifier in seen
                started += identifier not in seen
            seen.add(identifier)
    return {'low_links': linked, 'low_births': started}


def score(data, output, caches, protocol, policies, low):
    start = perf_counter()
    lengths = {sequence: len(frames) for sequence, frames in caches.items()}
    audit = {policy: {} for policy in policies}
    overall = {policy: [] for policy in policies}
    for sequence, frames in caches.items():
        predictions = {}
        for policy in policies:
            history, timing = track(frames, protocol, policy, low)
            predictions[policy] = {
                index: [(item['track_id'], item['bbox']) for item in frame]
                for index, frame in enumerate(history, 1)
            }
            audit[policy][sequence] = {**low_outcomes(history, protocol['high_threshold']),
                                       'association': stats(timing)}
            overall[policy].extend(timing)
        save_predictions(predictions, sequence, output)
    values = metrics(data / 'train', output, lengths, include_hota=True, variants=policies, include_counts=True)
    for policy in policies:
        counts = {key: sum(v[key] for v in audit[policy].values()) for key in ('low_links', 'low_births')}
        audit[policy]['COMBINED_SEQ'] = {**counts, 'association': stats(overall[policy])}
        for seq, row in values[policy].items():
            row.update(audit[policy][seq])
    return {'scores': values, 'frames': sum(lengths.values()), 'wall_seconds': perf_counter() - start}


def read_saved(path, inputs):
    if not path.is_file():
        return None
    result = json.loads(path.read_bytes())
    if result['inputs'] != inputs:
        raise ValueError(f'Inputs changed for {path}. Use a new --output directory.')
    return result


def development(args, protocol, caches, signatures, execution):
    inputs = {'sequences': signatures, 'protocol': protocol, 'execution': execution}
    scores = np.asarray([item.score for frames in caches.values() for row in frames for item in row])
    counts = np.histogram(scores, bins=SCORE_BINS)[0]
    distribution = [{'min': a, 'max_exclusive': b, 'count': int(count)}
                    for a, b, count in zip(SCORE_BINS, SCORE_BINS[1:], counts, strict=False)]
    directory = args.output / 'work' / 'development'
    baseline_path = directory / 'baseline.json'
    baseline = read_saved(baseline_path, inputs)
    if baseline is None:
        baseline = {'inputs': inputs, **score(args.data, directory / 'baseline', caches, protocol, POLICIES[:1], None)}
        write_json(baseline_path, baseline)
    trials = []
    for low in protocol['low_threshold_candidates']:
        path = directory / f'low-{low:g}.json'
        result = read_saved(path, inputs)
        if result is None:
            result = {'inputs': inputs, 'low_threshold': low,
                      **score(args.data, path.with_suffix(''), caches, protocol, POLICIES[1:], low)}
            write_json(path, result)
        trials.append({key: value for key, value in result.items() if key != 'inputs'})
    winner = max(trials, key=lambda t: (t['scores'][POLICIES[2]]['COMBINED_SEQ']['HOTA'], t['low_threshold']))
    report = {**inputs, 'score_distribution': distribution, 'baseline': baseline['scores'],
              'baseline_wall_seconds': baseline['wall_seconds'], 'trials': trials,
              'low_threshold': winner['low_threshold'],
              'selection_rule': 'maximize combined development HOTA of C; ties favor the higher floor'}
    write_json(args.output / 'development.json', report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--cache', type=Path, default=Path('results/video-perception/cache/scratch'))
    parser.add_argument('--protocol', type=Path, default=Path('experiments/low_score.json'))
    parser.add_argument('--output', type=Path, default=Path('results/low-score'))
    parser.add_argument('--detector-project', type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--baseline-report', type=Path, default=Path('results/video-perception/metrics.json'))
    args = parser.parse_args()
    args.weights = args.weights or args.detector_project / 'runs/scale-small/weights/selected.onnx'
    protocol = json.loads(args.protocol.read_bytes())
    low = min(protocol['low_threshold_candidates'])
    if not 0 <= low <= max(protocol['low_threshold_candidates']) < protocol['high_threshold'] <= 1:
        parser.error('The candidate floors must be within [0, high threshold)')
    if set(protocol['development']) & set(protocol['evaluation']):
        parser.error('Development and evaluation must use separate sequences')
    execution = {'trackeval': version('trackeval'), 'numpy': np.__version__, 'python': platform.python_version(),
                 'association_clock': 'perf_counter, score filtering through tracker output, no IO or trace',
                 'evaluation': 'MOT17 pedestrian preprocessing, CLEAR/Identity IoU 0.50, default HOTA'}
    dev, dev_manifest = load_inputs(args, protocol['development'], protocol['input_size'], low)
    tuned = development(args, protocol, dev, dev_manifest, execution)
    selected = tuned['low_threshold']
    print(f'Development selected low threshold {selected:g}', flush=True)
    fixed, fixed_manifest = load_inputs(args, protocol['evaluation'], protocol['input_size'], selected)
    frozen = {'protocol': protocol, 'low_threshold': selected, 'execution': execution,
              'weights_sha256': file_digest(args.weights), 'development': dev_manifest, 'evaluation': fixed_manifest}
    frozen_path = args.output / 'frozen.json'
    if frozen_path.is_file() and json.loads(frozen_path.read_bytes()) != frozen:
        raise ValueError('Frozen settings or cache hashes changed. Use a new --output directory.')
    write_json(frozen_path, frozen)

    path = args.output / 'evaluation.json'
    result = read_saved(path, frozen)
    if result is None:
        result = {'inputs': frozen, **score(args.data, args.output / 'work' / 'evaluation',
                                           fixed, protocol, POLICIES, selected)}
        previous = json.loads(args.baseline_report.read_bytes())['evaluation']['scratch']
        actual = result['scores'][POLICIES[0]]
        reference = previous['scores']['kalman']
        result['round3_baseline'] = {
            'exact_metric_match': all(actual[k][m] == reference[k][m] for k in reference for m in MATCHED_SCORES),
            'exact_cache_match': all(manifest['cache_sha256'] == previous['inputs'][k]['cache_sha256']
                                     for k, manifest in fixed_manifest.items()),
            'metrics': reference['COMBINED_SEQ'],
        }
        write_json(path, result)
    for policy, metrics_by_sequence in result['scores'].items():
        print(policy, metrics_by_sequence['COMBINED_SEQ'], flush=True)


if __name__ == '__main__':
    main()
