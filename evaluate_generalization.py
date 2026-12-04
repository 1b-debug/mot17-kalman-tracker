"""Compare tracker IDs on fixed MOT17 inputs with nested, seeded detection dropout."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from run_tracking import MAX_AGE, MATCH_IOU, load_rows, metadata, metrics, save_predictions, track_sequence
from tracker import associate, iou_matrix


def dropout(eligible, probability, seed, sequence_number):
    rng = np.random.default_rng(np.random.SeedSequence([seed, sequence_number]))
    kept = defaultdict(list)
    mask = []
    for frame, detections in sorted(eligible.items()):
        draws = rng.random(len(detections))
        for row, draw in zip(detections, draws):
            keep = draw >= probability
            mask.append(int(keep))
            if keep:
                kept[frame].append(row)
    return kept, sha256(bytes(mask)).hexdigest()


def ground_truth_matches(targets, tracks):
    boxes = [row[2:6] for row in targets]
    pairs = associate(boxes, [box for _, box in tracks], 0.50)
    return {int(targets[row][1]): {
        'id': int(tracks[col][0]), 'bbox': tracks[col][1].tolist(), 'gt_bbox': boxes[row].tolist(),
        'gt_iou': float(iou_matrix([boxes[row]], [tracks[col][1]])[0, 0]),
    } for row, col in pairs}


def examples(gt, eligible, retained, runs, length):
    """Inspect paired outputs with frame-local ground-truth matching at IoU 0.50."""
    previous = None
    earlier = {}
    prior_owner = {}
    recovery = swap = transfer = None
    for frame in range(1, length + 1):
        targets = [row for row in gt[frame] if row[6] > 0 and row[7] == 1]
        matches = {variant: ground_truth_matches(targets, tracks[frame]) for variant, tracks in runs.items()}
        kalman = matches['kalman']
        if swap is None and previous:
            previous_ids = {match['id']: target for target, match in previous['kalman'].items()}
            for target, match in kalman.items():
                other = previous_ids.get(match['id'])
                if other is None or other == target or target not in previous['kalman'] or other not in kalman:
                    continue
                if kalman[other]['id'] == previous['kalman'][target]['id']:
                    swap = {'targets': [target, other], 'frames': [frame - 1, frame], 'matches': {
                        variant: [{key: rows[variant].get(key) for key in (target, other)}
                                  for rows in (previous, matches)] for variant in runs}}
                    break
        for target, match in kalman.items():
            last_box = matches['last_box'].get(target)
            before = earlier.get(target)
            owner = prior_owner.get(match['id'])
            if transfer is None and owner and owner[1] != target and before and last_box:
                old_frame, old_kalman, old_box = before
                if (frame - owner[0] <= MAX_AGE + 1 and frame - old_frame <= MAX_AGE + 1
                        and old_kalman['id'] != match['id'] and old_box and old_box['id'] == last_box['id']):
                    transfer = {'target': target, 'frames': [old_frame, frame], 'kalman': [old_kalman, match],
                                'last_box': [old_box, last_box], 'previous_owner': {
                                    'frame': owner[0], 'target': owner[1], 'match': owner[2]}}
            if recovery is None and before and last_box:
                old_frame, old_kalman, old_box = before
                gap = frame - old_frame - 1
                if (1 <= gap <= MAX_AGE and old_kalman['id'] == match['id']
                        and old_box and old_box['id'] != last_box['id']):
                    gap_checks = []
                    for missing in range(old_frame + 1, frame):
                        annotation = next((row for row in gt[missing]
                                           if int(row[1]) == target and row[6] > 0 and row[7] == 1), None)
                        if annotation is None:
                            break
                        peak = []
                        for detections in (eligible[missing], retained[missing]):
                            peak.append(float(iou_matrix([annotation[2:6]],
                                                        [row[2:6] for row in detections]).max(initial=0)))
                        gap_checks.append({'frame': missing, 'before_dropout_iou': peak[0],
                                           'after_dropout_iou': peak[1]})
                    if (len(gap_checks) == gap and all(item['after_dropout_iou'] < 0.50 for item in gap_checks)
                            and any(item['before_dropout_iou'] >= 0.50 for item in gap_checks)):
                        recovery = {'target': target, 'frames': [old_frame, frame], 'gap': gap_checks,
                                    'kalman': [old_kalman, match], 'last_box': [old_box, last_box]}
            earlier[target] = (frame, match, last_box)
        for target, match in kalman.items():
            prior_owner[match['id']] = frame, target, match
        if recovery and swap and transfer:
            break
        previous = matches
    return {'recovery': recovery, 'swap': swap, 'identity_transfer': transfer}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--protocol', type=Path, default=Path('experiments/generalization.json'))
    parser.add_argument('--output', type=Path, default=Path('results/generalization'))
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    sequences = protocol['evaluation_sequences']
    threshold = protocol['minimum_detection_score']
    if set(sequences) & set(protocol['development_sequences']):
        parser.error('Development and evaluation sequences must be disjoint')
    if (MATCH_IOU, MAX_AGE) != (protocol['association_iou'], protocol['max_missing_frames']):
        parser.error('The tracker configuration does not match the frozen protocol')
    args.output.mkdir(parents=True, exist_ok=True)
    sources, lengths, detections, truth = {}, {}, {}, {}
    gt_dir = args.data / 'train'
    for sequence in sequences:
        root = gt_dir / sequence
        lengths[sequence] = metadata(args.data, sequence)['seqLength']
        det_file, gt_file = root / 'det/det.txt', root / 'gt/gt.txt'
        truth[sequence] = load_rows(gt_file)
        detections[sequence] = defaultdict(list, {
            frame: [row for row in rows if row[6] >= threshold and min(row[4:6]) > 0]
            for frame, rows in load_rows(det_file).items() if 1 <= frame <= lengths[sequence]
        })
        sources[sequence] = {
            'frames': lengths[sequence], 'eligible_boxes': sum(map(len, detections[sequence].values())),
            'detection_sha256': sha256(det_file.read_bytes()).hexdigest(),
            'ground_truth_sha256': sha256(gt_file.read_bytes()).hexdigest(),
        }

    trials = [(0, protocol['seeds'][0])] + [(p, seed) for p in protocol['dropout_probabilities']
                                            for seed in protocol['seeds']]
    report = {'protocol': protocol, 'sources': sources, 'trials': [], 'examples': {}}
    for level, seed in trials:
        trial = f'p{round(level * 100):02}-{seed}'
        path = args.output / 'raw' / trial
        inputs = {}
        for sequence in sequences:
            number = int(sequence.split('-')[1])
            eligible = detections[sequence]
            retained, mask_hash = dropout(eligible, level, seed, number)
            runs = track_sequence(retained, lengths[sequence], threshold)
            for history in runs.values():
                for frame, boxes in history.items():
                    symbols = [row[2:6].tolist() for row in retained[frame]]
                    if [box.tolist() for _, box in boxes] != symbols:
                        raise RuntimeError(f'Unexpected hypothesis geometry at {sequence} frame {frame}')
            save_predictions(runs, sequence, path)
            inputs[sequence] = {'retained_boxes': sum(map(len, retained.values())), 'mask_sha256': mask_hash}
            need_case = (not {'swap', 'identity_transfer'} <= report['examples'].keys()
                         or (level > 0 and 'recovery' not in report['examples']))
            if need_case:
                cases = examples(truth[sequence], eligible, retained, runs, lengths[sequence])
                for key, case in cases.items():
                    if key not in report['examples'] and case:
                        report['examples'][key] = {'sequence': sequence, 'trial': trial, **case}
        scores = metrics(gt_dir, path, lengths)
        report['trials'].append({'trial': trial, 'dropout': level, 'seed': seed, 'inputs': inputs, 'scores': scores})
        write_json(args.output / 'metrics.json', report)
        print(f'{trial}: evaluated {len(lengths)} sequences', flush=True)


if __name__ == '__main__':
    main()
