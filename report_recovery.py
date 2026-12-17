"""Verify T11 output hashes and summarize common detection gaps."""

import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("base", "age", "confirm", "priority", "relink", "joint")
GROUPS = {"dev": ["05", "09"], "eval": ["02", "04", "10", "11", "13"]}
OUTCOMES = ("same", "changed", "transfer", "suppressed")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def summarize(events: list[dict]) -> dict:
    summary = {}
    for method in METHODS:
        counts = Counter(e[method]["outcome"] for e in events)
        if set(counts) - set(OUTCOMES):
            raise ValueError("unknown recovery outcome")
        summary[method] = {key: counts[key] for key in OUTCOMES}
        summary[method]["same_rate"] = counts["same"] / len(events) if events else None
    return {"n": len(events), "outcomes": summary}


def select(events: list[dict]) -> dict:
    ordered = sorted(
        events, key=lambda e: (not e["occluded"], e["sequence"], e["after"], e["gt"])
    )
    cases = {}
    for event in ordered:
        a = event["base"]["outcome"]
        b = event["relink"]["outcome"]
        if (a == "same") != (b == "same"):
            cases.setdefault("gain" if b == "same" else "loss", event)
        if "transfer" in (a, b):
            cases.setdefault("wrong_owner", event)
        if {a, b} == {"same", "transfer"}:
            cases.setdefault("same_vs_transfer", event)
    return cases


def build(path: Path, split: str) -> dict:
    manifest = json.loads((path / "manifest.json").read_bytes())
    status = json.loads((path / "status.json").read_bytes())
    names = [f"MOT17-{i}-FRCNN" for i in GROUPS[split]]
    required = {"diagnostics.json", "manifest.json", "scores.json"}
    for name in names:
        for method in METHODS:
            required.add(f"tracks/{method}/data/{name}.txt")
            required.add(f"{name}-{method}.csv")
    if manifest["split"] != split or set(status["files"]) != required:
        raise ValueError("unexpected split or incomplete output")
    for filename, value in status["files"].items():
        if digest(path / filename) != value:
            raise ValueError("hash mismatch: " + filename)
    for filename, value in manifest["sources"].items():
        if (
            sha256((ROOT / filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != value
        ):
            raise ValueError("frozen input differs: " + filename)
    diagnostics = json.loads((path / "diagnostics.json").read_bytes())
    scores = json.loads((path / "scores.json").read_bytes())
    if set(diagnostics) != set(names) or set(scores) != set(METHODS):
        raise ValueError("invalid method or sequence coverage")
    events = {
        name: [dict(e, sequence=name) for e in row["events"]]
        for name, row in diagnostics.items()
    }
    events["COMBINED_SEQ"] = list(chain.from_iterable(events.values()))
    counts = {
        name: {
            "all": summarize(rows),
            "low_visibility": summarize([r for r in rows if r["occluded"]]),
        }
        for name, rows in events.items()
    }
    timing = {
        name: {k: v for k, v in row.items() if k != "events"}
        for name, row in diagnostics.items()
    }
    return {
        "manifest": manifest,
        "status": status,
        "scores": scores,
        "gaps": counts,
        "timings": timing,
        "cases": select(events["COMBINED_SEQ"]),
    }


def replay(data: dict) -> None:
    for split, ids in GROUPS.items():
        result = data[split]
        names = {f"MOT17-{i}-FRCNN" for i in ids}
        groups = result["gaps"]
        if set(groups) != names | {"COMBINED_SEQ"} or set(result["scores"]) != set(
            METHODS
        ):
            raise ValueError("incomplete summary")
        for kind in ("all", "low_visibility"):
            combined = groups["COMBINED_SEQ"][kind]
            for method in METHODS:
                counts = combined["outcomes"][method]
                for outcome in OUTCOMES:
                    if counts[outcome] != sum(
                        groups[n][kind]["outcomes"][method][outcome] for n in names
                    ):
                        raise ValueError("unbalanced outcomes")
                if (
                    sum(counts[o] for o in OUTCOMES) != combined["n"]
                    or counts["same_rate"] != counts["same"] / combined["n"]
                ):
                    raise ValueError("denominator mismatch")
        scores = result["scores"]
        low = groups["COMBINED_SEQ"]["low_visibility"]["outcomes"]
        print(split, "HOTA IDF1 IDSW Frag same changed transfer suppressed")
        for method in METHODS:
            if set(scores[method]) != set(groups):
                raise ValueError("missing sequence")
            values = scores[method]["COMBINED_SEQ"]
            print(
                method,
                *(round(100 * values[k], 3) for k in ("HOTA", "IDF1")),
                values["IDSW"],
                values["Frag"],
                *(low[method][k] for k in OUTCOMES),
            )
        delta = 100 * (
            scores["relink"]["COMBINED_SEQ"]["HOTA"]
            - scores["base"]["COMBINED_SEQ"]["HOTA"]
        )
        wrong = low["relink"]["transfer"] - low["base"]["transfer"]
        print(
            f"delta HOTA {delta:+.4f}, delta transfer {wrong:+d}, criterion met {delta >= 0.2 and wrong <= 0}"
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=2, type=Path, metavar=("DEV", "EVAL"))
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/recovery/summary.json"
    )
    args = parser.parse_args()
    if args.runs:
        data = {
            split: build(folder, split)
            for split, folder in zip(GROUPS, args.runs, strict=True)
        }
        replay(data)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(data, stream, allow_nan=False, indent=2)
            stream.write("\n")
    else:
        replay(json.loads(args.output.read_bytes()))
