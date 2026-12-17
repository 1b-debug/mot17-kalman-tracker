"""Run causal association first, then diagnose common detection gaps with labels."""

import csv
import json
import platform
import subprocess
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from recovery import POLICIES, RecoveryTracker, assign
from run_tracking import load_rows, metadata, metrics, save_predictions
from tracker import iou_matrix

SPLITS = {"dev": ["05", "09"], "eval": ["02", "04", "10", "11", "13"]}


def gaps(labels: dict, boxes: dict, frames: int) -> list[dict]:
    """Sequence-local GT attribution, independent of all tracker assignments."""
    last = {}
    visible = {}
    events = []
    for frame in range(1, frames + 1):
        valid = [r for r in labels[frame] if r[6] > 0 and r[7] == 1]
        for r in valid:
            visible[int(r[1]), frame] = float(r[8])
        overlap = iou_matrix([r[2:6] for r in valid], boxes[frame])
        for row, col in assign(overlap, 0.5):
            gt = int(valid[row][1])
            if gt in last:
                old, prior = last[gt]
                missed = frame - old - 1
                if 1 <= missed <= 24:
                    span = [visible.get((gt, t)) for t in range(old + 1, frame)]
                    if None not in span:
                        events.append(
                            {
                                "gt": gt,
                                "before": old,
                                "after": frame,
                                "first": prior,
                                "last": col,
                                "min_visibility": min(span),
                                "occluded": min(span) < 0.5,
                            }
                        )
            last[gt] = (frame, col)
    return events


def assignments(labels: dict, boxes: dict, frames: int) -> dict:
    owners = {}
    for frame in range(1, frames + 1):
        targets = [r for r in labels[frame] if r[6] > 0 and r[7] == 1]
        overlap = iou_matrix([r[2:6] for r in targets], boxes[frame])
        for row, col in assign(overlap, 0.5):
            owners[frame, col] = int(targets[row][1])
    return owners


def diagnose(events: list, owners: dict, ids: dict) -> list:
    previous = {}
    source = {}
    for frame, values in ids.items():
        for col, identity in enumerate(values):
            if identity and (frame, col) in owners:
                source[frame, col] = previous.get(identity)
                previous[identity] = owners[frame, col]
    out = []
    for event in events:
        first = ids[event["before"]][event["first"]]
        last = ids[event["after"]][event["last"]]
        prior = source.get((event["after"], event["last"]))
        if not first or not last:
            outcome = "suppressed"
        elif prior is not None and prior != event["gt"]:
            outcome = "transfer"
        elif first == last:
            outcome = "same"
        else:
            outcome = "changed"
        out.append(
            {
                "before_id": first,
                "after_id": last,
                "previous_gt": prior,
                "outcome": outcome,
            }
        )
    return out


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def dump(path: Path, obj: object) -> None:
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8", newline="\n"
    )


def run(data: Path, out: Path, split: str) -> None:
    sequences = [f"MOT17-{n}-FRCNN" for n in SPLITS[split]]
    hashes = json.loads(Path("experiments/recovery-inputs.json").read_bytes())
    required = {
        f"train/MOT17-{n}-FRCNN/{suffix}"
        for group in SPLITS.values()
        for n in group
        for suffix in ("det/det.txt", "gt/gt.txt", "seqinfo.ini")
    }
    if set(hashes) != required:
        raise ValueError("input manifest is incomplete")
    for name, expected in hashes.items():
        if name.split("/")[1] in sequences and digest(data / name) != expected:
            raise ValueError(f"changed input: {name}")
    out.mkdir(parents=True, exist_ok=False)
    files = [
        "study_recovery.py",
        "run_tracking.py",
        "tracker.py",
        "recovery.py",
        "lifecycle.py",
        "experiments/recovery-inputs.json",
        "requirements-recovery.txt",
        "experiments/recovery.md",
    ]
    manifest = {
        "utc": datetime.now(UTC).isoformat(),
        "split": split,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "sources": {
            name: sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in files
        },
        "inputs": hashes,
    }
    manifest.update(
        run_id=out.name,
        cpu=platform.processor(),
        python=platform.python_version(),
        system=platform.system(),
        dirty=subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ).splitlines(),
        command=f"python study_recovery.py {split} DATA OUTPUT",
        seed=None,
    )
    dump(out / "manifest.json", manifest)
    lengths = {}
    diagnostics = {}
    for seq in sequences:
        info = metadata(data, seq)
        length = lengths[seq] = info["seqLength"]
        rows = load_rows(data / "train" / seq / "det/det.txt")
        boxes = {
            f: np.array(
                [r[2:6] for r in rows[f] if r[6] >= 0.5 and min(r[4:6]) > 0]
            ).reshape(-1, 4)
            for f in range(1, length + 1)
        }
        outputs = {}
        times = {}
        for method, policy in POLICIES.items():
            start = RecoveryTracker(policy)
            ids = {}
            latency = []
            for frame, observations in boxes.items():
                stamp = perf_counter()
                ids[frame] = start.step(frame, observations)
                latency.append((perf_counter() - stamp) * 1000)
            outputs[method] = ids
            times[method] = {
                "first_ms": latency[0],
                "p50_p95_ms": np.percentile(latency[10:], [50, 95]).tolist(),
            }
            with (out / f"{seq}-{method}.csv").open("w", newline="") as f:
                csv.writer(f).writerows(
                    (frame, ms) for frame, ms in enumerate(latency, 1)
                )
            save_predictions(
                {
                    method: {
                        frame: [
                            (i, b)
                            for i, b in zip(values, boxes[frame], strict=True)
                            if i
                        ]
                        for frame, values in ids.items()
                    }
                },
                seq,
                out,
            )
            print(seq, method, times[method], flush=True)
        labels = load_rows(data / "train" / seq / "gt/gt.txt")
        events = gaps(labels, boxes, length)
        owners = assignments(labels, boxes, length)
        for method, ids in outputs.items():
            decisions = diagnose(events, owners, ids)
            for event, decision in zip(events, decisions, strict=True):
                event[method] = decision
        diagnostics[seq] = {
            "frame_rate": info["frameRate"],
            "length": length,
            "timing": times,
            "events": events,
        }
        dump(out / "diagnostics.json", diagnostics)
    scores = metrics(
        data / "train",
        out,
        lengths,
        variants=POLICIES,
        include_hota=True,
        include_counts=True,
        include_fragments=True,
    )
    if set(scores) != set(POLICIES) or any(
        set(values) != set(sequences) | {"COMBINED_SEQ"} for values in scores.values()
    ):
        raise ValueError("incomplete TrackEval matrix")
    dump(out / "scores.json", scores)
    dump(
        out / "status.json",
        {
            "finished": datetime.now(UTC).isoformat(),
            "files": {
                str(p.relative_to(out).as_posix()): digest(p)
                for p in out.rglob("*")
                if p.is_file()
            },
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output, args.split)
