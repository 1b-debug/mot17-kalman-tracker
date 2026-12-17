"""Build an identity timeline from actual endpoint diagnostics, without raw imagery."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def render(cases: dict) -> str:
    shapes = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="420" viewBox="0 0 960 420">',
        "<title>MOT17 recovery • Same endpoints, two association rules</title>",
        '<rect width="960" height="420" fill="#f5f8fc" rx="14"/>',
        '<g font-family="Arial, sans-serif" fill="#122d48">',
    ]

    def label(
        x: int,
        y: int,
        value: str,
        size: int = 17,
        ink: str = "#122d48",
        bold: bool = False,
    ) -> None:
        weight = 700 if bold else 400
        shapes.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{ink}">{value}</text>'
        )

    label(25, 37, "MOT17  /  ID before and after a detection gap", 24, bold=True)
    for i, key in enumerate(("gain", "loss", "same_vs_transfer")):
        record = cases[key]
        y = 65 + 111 * i
        name = record["sequence"].split("-")[1]
        label(25, y + 14, f"Seq {name}   ·   GT {record['gt']}", 18, bold=True)
        label(25, y + 42, f"Frame {record['before']} → {record['after']}")
        label(
            25,
            y + 69,
            f"Min. visibility {record['min_visibility']:.2f}",
            15,
            ink="#536780",
        )
        for j, method in enumerate(("base", "relink")):
            item = record[method]
            cy = y + 14 + 40 * j
            color = "#08786f" if item["outcome"] == "same" else "#af3c24"
            label(274, cy, method.capitalize(), 17, bold=True)
            label(370, cy, f"ID {item['before_id']}")
            shapes.append(
                f'<path d="M 448 {cy - 6} h 113" stroke="#6c8195" stroke-width="2" stroke-dasharray="5 5"/>'
            )
            label(580, cy, f"ID {item['after_id']}", 17, ink=color, bold=True)
            outcome = {
                "transfer": f"Previously GT {item['previous_gt']}",
                "changed": "Changed ID",
                "same": "Same ID",
                "suppressed": "Suppressed",
            }[item["outcome"]]
            label(687, cy, outcome, 17, ink=color)
        shapes.append(f'<path d="M25 {y + 86} H 930" stroke="#cddae8"/>')
    label(
        25,
        405,
        "Dashed line = unmatched frames. IDs are local to each method. Visibility below 0.50 is an occlusion proxy.",
        15,
    )
    return "\n".join([*shapes, "</g></svg>", ""])


if __name__ == "__main__":
    folder = ROOT / "results/recovery"
    result = json.loads((folder / "summary.json").read_bytes())
    (folder / "timeline.svg").write_text(
        render(result["eval"]["cases"]), encoding="utf8", newline="\n"
    )
