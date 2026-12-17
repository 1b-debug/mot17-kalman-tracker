from collections import defaultdict

import numpy as np

from study_recovery import assignments, diagnose, gaps


def test_wrong_owner_and_changed_id():
    boxes = {1: [[0, 0, 8, 20]], 2: [[40, 0, 8, 20]], 3: [[0, 0, 8, 20]]}
    labels = defaultdict(list)
    for frame in boxes:
        labels[frame].append([frame, 7, 0, 0, 8, 20, 1, 1, 0.2 if frame == 2 else 1.0])
    labels[2].append([2, 8, 40, 0, 8, 20, 1, 1, 1])
    labels[2].append([2, 9, 0, 0, 8, 20, 1, 7, 1])
    events = gaps(labels, boxes, 3)
    assert len(events) == 1 and events[0]["occluded"]
    owners = assignments(labels, boxes, 3)
    for ids, expected in [
        ([1, 2, 1], "same"),
        ([1, 2, 2], "transfer"),
        ([1, 2, 3], "changed"),
        ([0, 2, 3], "suppressed"),
    ]:
        results = diagnose(
            events, owners, {t: [identifier] for t, identifier in enumerate(ids, 1)}
        )
        assert results[0]["outcome"] == expected
    labels[2].pop(0)
    assert not gaps(labels, boxes, 3)


def test_perfect_trackeval(tmp_path):
    from run_tracking import metrics, save_predictions

    seq = "MOT17-05-FRCNN"
    folder = tmp_path / seq / "gt"
    folder.mkdir(parents=True)
    (folder / "gt.txt").write_text("1,42,0,0,8,20,1,1,1\n2,42,0,0,8,20,1,1,1\n")
    save_predictions(
        {"perfect": {t: [(7, np.array([0, 0, 8, 20]))] for t in (1, 2)}}, seq, tmp_path
    )
    result = metrics(
        tmp_path,
        tmp_path,
        {seq: 2},
        include_hota=True,
        variants=["perfect"],
        include_fragments=True,
    )
    scores = result["perfect"]["COMBINED_SEQ"]
    assert scores["HOTA"] == scores["IDF1"] == 1 and scores["Frag"] == 0
