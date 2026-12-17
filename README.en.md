# Pedestrian tracking after detection gaps

[Transferring track retention to KITTI 3D tracking](docs/transfer.md)

[中文](README.md) · [Protocol and reproduction](docs/recovery.md) · [Results](results/recovery/summary.json) · [Tracker](recovery.py) · [Rights and sources](LICENSE.md)

Can the last observed box recover a pedestrian's identity after a gap? On five previously evaluated MOT17 sequences (3,954 frames), we froze public Faster R-CNN detections and offered unmatched dormant tracks one more association pass. Across 287 low-visibility gaps, same-ID returns rose from **65 to 69** and wrong-owner transfers fell from 97 to 96. Combined HOTA went from **46.190 to 46.206**. The unrounded gain of 0.0154 points missed the preregistered 0.20-point threshold.

![Identity transitions before and after three detection gaps](results/recovery/timeline.svg)

In sequence 13, GT 72 was missing from the matched detections between frames 160 and 162. The baseline assigned ID 119, most recently matched to GT 73. Relinking kept ID 115. Visibility was 1.00 during this gap, so this specific example says little about occlusion. In sequence 10, GT 39 changed ID only in the relinking run. IDs are local to each run.

With Python 3.11, run `python report_recovery.py` to check published counts and the decision rule. The [bilingual appendix](docs/recovery.md) gives all six controls, mathematical definitions, resource measurements, data acquisition and a full rerun. [Frozen plan](experiments/recovery.md)

### Four-frame demonstration

Use an isolated Python 3.11 environment at the repository root. The input is synthetic and requires no dataset or model download.

```sh
python -m pip install -r requirements-recovery.txt
python demo_recovery.py
```

A person moves four pixels to the right, goes undetected in frame 3 and returns to the last observed position in frame 4. The baseline emits `[[1], [1], [], [2]]` and relinking emits `[[1], [1], [], [1]]`. A different person entering that location could trigger the same relink. All seven MOT17 sequences have prior use, which limits generalization claims.

## Historical experiments

Earlier comparisons used video inference and their own detection caches. On the same five-sequence split, the COCO-trained YOLO11n tracker achieved HOTA 26.21 with high scores only, 25.37 with a lower threshold and 27.68 with a second association pass. The second pass caused 51 more identity switches than the high-score baseline. The separate official-weight Kalman reference achieved 32.96. The public-detection study above uses different input boxes.

[Video pipeline](docs/video-perception.md) · [Low-score experiment](docs/low-score.md) · [Earlier public detections](docs/public-box-tracking.md) · [Replay](results/low-score/demo.svg)

Codex implemented and ran the recovery study, verification and documentation in collaboration with the portfolio owner. TrackEval provides benchmark evaluation. Project code covers the causal lifecycle, association policies and common-gap diagnostic. SciPy solves the cost matrix, checked against the project's own Hungarian implementation.
