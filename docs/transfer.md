# 轨迹寿命迁移 / Transferring track retention

[生命周期实现 / Lifecycle](../lifecycle.py) · [MOT17](recovery.md)

旗舰项目将本仓库的 Lifecycle 用于 KITTI Tracking 七个留出序列。连续漏测超过上限才删除。比较固定噪声 F 的 12 帧保留与 F24 的 24 帧保留，两个传感器同时失联。标称 10 Hz。三维系统以世界坐标预测，依赖双目标定、点云和自车运动。二维 MOT17 的框距离、像素尺度与帧率均没有直接移用。

| 双路失联 / Gap | 共同事件 / Common | 原 ID 恢复 / Restored (12 → 24) | 首次异 ID / Different first ID (12 → 24) |
|---|---:|---:|---:|
| 0.5 s | 77 | 67 → 64 | 11 → 16 |
| 1.0 s | 64 | 49 → 48 | 13 → 16 |
| 2.0 s | 57 | 0 → 42 | 47 → 13 |

主类为车辆。事件需两组在中断前一帧均匹配，真值持续有效至恢复后一秒观察窗结束。以三维 IoU ≥ 0.25 诊断。恢复原 ID 与首次异 ID 可以同时发生，后者含重新起轨。20 帧断流必然超过 12 帧上限，延长保留在这个条件下有效。两种较短断流出现相反变化。最早 20 帧案例在 0010 的第 20 帧开始，原 ID 2 在 F24 的第 40 帧找回，F 的首次匹配为第 42 帧的新 ID 12。

The flagship uses this lifecycle on seven held-out KITTI Tracking sequences with world-frame predictions, stereo calibration, LiDAR and ego motion. A track expires after more than 12 or 24 consecutive misses at nominal 10 Hz. No MOT17 image-space threshold is transferred. The counts concern cars matched by both methods before each outage with valid ground truth throughout the event and a one-second recovery window. Diagnostic 3D IoU is at least 0.25. A first different ID can reflect a new birth and can precede recovery of the original ID. The longer lifetime spans the two-second gap by design. Both shorter gaps have fewer recoveries and more first-ID errors. In sequence 0010, the first 20-frame outage starts at frame 20. F24 recovers ID 2 at frame 40. F first matches new ID 12 at frame 42.

Source / 复核入口 · `1b-debug/robust-multisensor-tracking`, `docs/tracking-v1.md`, `summarize.py`, `results/tracking-v1/summary.json` → Car → recovery. Frozen tracking code f60baff7aeffbafc3cfc023e30a395694d94c87e. This repository supplied lifecycle code at 472937f0d7410775da83147040ee5dad52d7ebb7. Codex compiled these tables from the preregistered runs.
