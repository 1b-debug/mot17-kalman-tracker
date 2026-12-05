"""Find and record low-score continuity and cross-person associations on fixed MOT17 videos."""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path

from evaluate_low_score import POLICIES, track
from evaluate_video import write_json
from observations import file_digest, read_cache
from perception import observation_event, write_match_log
from run_tracking import load_rows
from tracker import associate, iou_matrix


GT_IOU = .50


def align(targets, history, high, policy):
    result = []
    for frame, items in enumerate(history, 1):
        gt = targets[frame - 1]
        pairs = associate(list(gt.values()), [item['bbox'] for item in items], GT_IOU)
        ids = list(gt)
        row = {}
        for left, right in pairs:
            item = items[right]
            annotation = ids[left]
            event = observation_event(item, frame, high, policy == POLICIES[2])
            row[annotation] = {**event, 'gt_iou': float(iou_matrix([gt[annotation]], [item['bbox']])[0, 0])}
        result.append(row)
    return result


def scan(targets, aligned):
    a, _, c = (aligned[key] for key in POLICIES)
    a_frames = defaultdict(list)
    for index, values in enumerate(a):
        for gt_id in values:
            a_frames[gt_id].append(index)
    positives, negatives = [], []
    for index, values in enumerate(c):
        for gt_id, item in values.items():
            if item['stage'] != 'low':
                continue
            track_id = item['track_id']
            prior = item['match']['previous_observation_frame'] - 1
            owner = next((g for g, row in c[prior].items() if row['track_id'] == track_id), None)
            if owner is not None and owner != gt_id and owner in targets[index]:
                negatives.append((index, prior, owner, gt_id, track_id, item['gt_iou']))
            if owner != gt_id or gt_id in a[index]:
                continue
            seen = a_frames[gt_id]
            point = bisect_left(seen, index)
            if point == 0 or point == len(seen):
                continue
            before, after = seen[point - 1], seen[point]
            if after - before > 30 or not all(c[j].get(gt_id, {}).get('track_id') == track_id for j in (before, after)):
                continue
            between = [c[j].get(gt_id) for j in range(before + 1, after)]
            if any(row is not None and row['track_id'] != track_id for row in between):
                continue
            reset = a[before][gt_id]['track_id'] != a[after][gt_id]['track_id']
            positives.append((reset, index, before, after, gt_id, track_id, sum(row is not None for row in between)))
    return positives, negatives


def evidence(sequence, targets, aligned, detections, *, focus, first, last, anchor, low, high, header):
    rows = []
    for index in range(max(0, first), min(len(targets), last + 1)):
        present = {g: targets[index][g] for g in focus if g in targets[index]}
        low_candidates = {}
        for g, box in present.items():
            candidates = [item for item in detections[index] if low <= item.score < high]
            if candidates:
                overlaps = iou_matrix([box], [item.bbox for item in candidates])[0]
                best = int(overlaps.argmax())
                if overlaps[best] >= .30:
                    low_candidates[g] = {'bbox': candidates[best].bbox, 'score': candidates[best].score,
                                         'gt_iou': float(overlaps[best])}
        rows.append({'frame': index + 1, 'gt': present, 'low_candidates': low_candidates,
                     'predictions': {key: {g: items[index].get(g) for g in focus} for key, items in aligned.items()}})
    return {'sequence': sequence, 'annotation_ids': focus, 'anchor_frame': anchor + 1,
            'annotation_raster': header['reference_size'], 'source_fps': header['fps'], 'frames': rows}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--cache', type=Path, default=Path('results/video-perception/cache/scratch'))
    parser.add_argument('--results', type=Path, default=Path('results/low-score'))
    args = parser.parse_args()
    frozen = json.loads((args.results / 'frozen.json').read_bytes())
    protocol = frozen['protocol']
    low, high = frozen['low_threshold'], protocol['high_threshold']
    coverage = {}
    best_positive = best_negative = None
    for name, checks in frozen['evaluation'].items():
        directory = args.cache if checks['cache_location'] == 'shared input cache' else args.results / 'cache'
        path = directory / name / 'detections.jsonl'
        gt_path = args.data / 'train' / name / 'gt/gt.txt'
        if file_digest(path) != checks['cache_sha256'] or file_digest(gt_path) != checks['labels_sha256']:
            raise ValueError(f'Case input changed after evaluation: {name}')
        header, detections, _ = read_cache(path)
        gt = load_rows(gt_path)
        targets = [{int(row[1]): row[2:6].tolist() for row in gt[i] if row[6] > 0 and row[7] == 1}
                   for i in range(1, len(detections) + 1)]
        aligned = {}
        for policy in POLICIES:
            history, _ = track(detections, protocol, policy, low, trace=True)
            log = args.results / 'work' / 'matches' / policy / f'{name}.jsonl'
            log.parent.mkdir(parents=True, exist_ok=True)
            write_match_log(log, history, high, policy == POLICIES[2])
            aligned[policy] = align(targets, history, high, policy)
        positives, negatives = scan(targets, aligned)
        coverage[name] = {'frames': len(detections), 'continuity_events': len(positives),
                          'continuity_events_with_A_reset': sum(row[0] for row in positives),
                          'low_link_changes_gt_owner': len(negatives)}

        for reset, index, before, after, gt_id, identifier, recovered in positives:
            rank = (reset, recovered == after - before - 1, recovered, -(after - before))
            if best_positive is None or rank > best_positive[0]:
                case = evidence(name, targets, aligned, detections, focus=[gt_id], first=before - 4,
                                last=after + 6, anchor=index, low=low, high=high, header=header)
                a = aligned[POLICIES[0]]
                case.update({'C_preserved_id': identifier, 'A_before_id': a[before][gt_id]['track_id'],
                             'A_after_id': a[after][gt_id]['track_id'], 'before_frame': before + 1,
                             'after_frame': after + 1, 'A_reset': reset,
                             'interior_C_observations': recovered})
                best_positive = rank, case
        for index, prior, owner, gt_id, identifier, overlap in negatives:
            rank = (prior == index - 1, owner in aligned[POLICIES[0]][index],
                    aligned[POLICIES[2]][index][gt_id]['association_iou'], overlap)
            if best_negative is None or rank > best_negative[0]:
                case = evidence(name, targets, aligned, detections, focus=[owner, gt_id], first=prior - 7,
                                last=index + 10, anchor=index, low=low, high=high, header=header)
                case.update({'C_crossed_id': identifier, 'C_previous_gt_id': owner, 'C_current_gt_id': gt_id,
                             'previous_frame': prior + 1})
                best_negative = rank, case
        print(name, coverage[name], flush=True)
    write_json(args.results / 'cases.json', {
        'scope': 'per-frame IoU matching to valid pedestrian annotations for diagnosis',
        'diagnostic_gt_iou': GT_IOU, 'sequences': coverage,
        'continued_through_low_score': best_positive[1] if best_positive else None,
        'low_score_cross_person_link': best_negative[1] if best_negative else None,
    })


if __name__ == '__main__':
    main()
