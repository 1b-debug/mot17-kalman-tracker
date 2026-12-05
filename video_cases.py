"""Diagnose detector gaps and wrong associations using frame-local MOT labels."""

from tracker import associate, iou_matrix


MATCH = 0.50


def align(frame, truth, tracks):
    targets = [row for row in truth[frame] if row[6] > 0 and row[7] == 1]
    pairs = associate([row[2:6] for row in targets], [item['bbox'] for item in tracks], MATCH)
    return {int(targets[row][1]): evidence(frame, targets[row], tracks[col]) for row, col in pairs}


def evidence(frame, target, track):
    return {'frame': frame, 'target_id': int(target[1]), 'ground_truth_bbox': target[2:6].tolist(),
            'visibility': float(target[8]), 'ground_truth_iou': float(iou_matrix([target[2:6]], [track['bbox']])[0, 0]),
            **track}


def candidate(box, detections):
    overlap = iou_matrix([box], [item.bbox for item in detections])[0]
    if not len(overlap):
        return None
    i = int(overlap.argmax())
    return {'bbox': detections[i].bbox, 'score': detections[i].score, 'ground_truth_iou': float(overlap[i])}


def gap_evidence(target_id, first, last, truth, detections, threshold):
    frames = []
    for frame in range(first + 1, last):
        gt = next((row for row in truth[frame] if int(row[1]) == target_id and row[6] > 0 and row[7] == 1), None)
        if gt is None:
            return None
        accepted = candidate(gt[2:6], [box for box in detections[frame - 1] if box.score >= threshold])
        if accepted and accepted['ground_truth_iou'] >= MATCH:
            return None
        frames.append({'frame': frame, 'ground_truth_bbox': gt[2:6].tolist(), 'visibility': float(gt[8]),
                       'best_cached_detection': candidate(gt[2:6], detections[frame - 1]),
                       'best_above_threshold_detection': accepted, 'track_id': None})
    return frames


def find_cases(truth, detections, history, threshold, max_age):
    broken = swapped = None
    previous, last_target, last_owner, last_seen = {}, {}, {}, {}
    for frame, tracks in enumerate(history, 1):
        current = align(frame, truth, tracks)
        for target, later in current.items():
            before = last_target.get(target)
            track = later['track_id']
            if before and track != before['track_id']:
                old_frame = last_seen[before['track_id']]
                gap = frame - before['frame'] - 1
                if (broken is None and later['match'] is None and old_frame == before['frame']
                        and max_age < gap <= 4 * (max_age + 1)):
                    missing = gap_evidence(target, before['frame'], frame, truth, detections, threshold)
                    if missing:
                        broken = {'target_id': target, 'before': before, 'gap': missing, 'after': later}
                owner = last_owner.get(track)
                if (swapped is None and owner and owner['target_id'] in current and owner['target_id'] != target
                        and target in previous and later['match'] is not None
                        and frame - owner['frame'] <= max_age + 1):
                    other = current[owner['target_id']]
                    swapped = {'before': before, 'previous_owner': owner, 'after': later,
                               'other_target_at_same_frame': other}
        for target, current_frame in current.items():
            last_target[target] = current_frame
            last_owner[current_frame['track_id']] = current_frame
        for item in tracks:
            last_seen[item['track_id']] = frame
        previous = current
        if broken and swapped:
            break
    return {'detection_gap': broken, 'wrong_association': swapped}


def audit_report(directory, data):
    """Recompute the case windows independently from the frozen detection cache."""
    import json

    from observations import read_cache
    from perception import associate_frames
    from run_tracking import VARIANTS, load_rows

    report = json.loads((directory / 'metrics.json').read_bytes())
    gate = report['association_iou']
    age = report['protocol']['max_age_frames']
    audited = {}
    for kind, case in report['cases'].items():
        sequence, detector, method = case['sequence'], case['detector'], case['association']
        threshold = report['thresholds'][detector]
        cache = directory / 'cache' / detector / sequence / 'detections.jsonl'
        _, detections, _ = read_cache(cache)
        history, _ = associate_frames(detections, VARIANTS[method], threshold, gate, age, trace=True)
        truth = load_rows(data / 'train' / sequence / 'gt/gt.txt')
        before, after = case['before'], case['after']
        start = before['frame']
        targets = [before['target_id']]
        if kind == 'wrong_association':
            owner = case['previous_owner']
            start = min(start, owner['frame'])
            targets.append(owner['target_id'])
        frames = {}
        for frame in range(start, after['frame'] + 1):
            matches = align(frame, truth, history[frame - 1])
            visible = {int(row[1]): row for row in truth[frame] if row[6] > 0 and row[7] == 1}
            evidence_by_target = {}
            for target in targets:
                label = visible.get(target)
                if label is not None:
                    observed = detections[frame - 1]
                    evidence_by_target[target] = {'ground_truth_bbox': label[2:6].tolist(),
                         'visibility': float(label[8]), 'track_match': matches.get(target),
                         'best_cached_detection': candidate(label[2:6], observed),
                         'best_above_threshold_detection': candidate(label[2:6], [o for o in observed if o.score >= threshold])}
            frames[frame] = evidence_by_target
        assert frames[before['frame']][targets[0]]['track_match']['track_id'] == before['track_id']
        last_match = frames[after['frame']][targets[0]]['track_match']
        assert last_match['track_id'] == after['track_id'] and last_match['ground_truth_iou'] >= MATCH
        if kind == 'detection_gap':
            assert after['frame'] - before['frame'] - 1 > age and last_match['match'] is None
            for number in range(before['frame'] + 1, after['frame']):
                missed = frames[number][targets[0]]
                accepted = missed['best_above_threshold_detection']
                assert missed['track_match'] is None and (accepted is None or accepted['ground_truth_iou'] < MATCH)
                assert all(row['track_id'] != before['track_id'] for row in history[number - 1])
        else:
            original_owner = frames[owner['frame']][targets[1]]['track_match']
            other = frames[after['frame']][targets[1]]['track_match']
            assert original_owner['track_id'] == last_match['track_id'] != other['track_id']
            assert before['track_id'] != last_match['track_id'] and last_match['match']['association_iou'] >= gate
        audited[kind] = {'sequence': sequence, 'detector': detector, 'association': method, 'threshold': threshold,
                         'match_iou': MATCH, 'association_gate': gate, 'max_age_frames': age, 'frames': frames}
    assert set(audited) == {'detection_gap', 'wrong_association'}, 'Both case types must be verified'
    (directory / 'cases_audit.json').write_text(json.dumps(audited, indent=2, allow_nan=False) + '\n',
                                                 encoding='utf-8', newline='\n')


if __name__ == '__main__':
    from argparse import ArgumentParser
    from pathlib import Path

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--results', type=Path, default=Path('results/video-perception'))
    cli.add_argument('--data', type=Path, default=Path('data'))
    opts = cli.parse_args()
    audit_report(opts.results, opts.data)
