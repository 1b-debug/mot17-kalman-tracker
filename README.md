# 离线视频行人感知

把 [COCO 自训 YOLO11n](https://github.com/1b-debug/coco2017-scratch-detector) 和 MOT17 目标跟踪接起来。从视频或图像序列生成带置信度的检测框、带 ID 的轨迹和可播放的回放，并把检测缓存冻结下来，方便单独比较关联方法。

在 **MOT17 五段共 3,954 帧**上，自训检测器换用卡尔曼关联后，ID 切换从 **1,265 降到 1,014**，HOTA 从 **26.12 升至 26.21**。固定卡尔曼关联时，官方权重的 HOTA 为 **32.96**。同样是卡尔曼，个别序列的分数和 ID 切换也会变差。

![离线视频感知短演示，左侧自训 YOLO11n，右侧官方预训练 YOLO11n](results/video-perception/demo.svg)

[直接打开短演示](results/video-perception/demo.svg) · [入口代码](perception.py) · [完整实验结果](results/video-perception/metrics.json) · [复现说明](docs/video-perception.md) · [原有公共检测框实验](docs/public-box-tracking.md)

短演示播放实际检测框和跟踪 ID，只显示模型输出的几何图形。原视频由 MOTChallenge 提供，可在本地运行时加入回放背景。 [MOT17 官方档案](https://motchallenge.net/data/MOT17/)

## 2×2 实测

| 检测器 | 关联方法 | IDF1 | IDSW | HOTA | DetA | AssA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| COCO 自训 YOLO11n | 上一框匹配 | 27.24 | 1,265 | 26.12 | 23.77 | 29.27 |
| COCO 自训 YOLO11n | 卡尔曼预测 | 27.83 | 1,014 | 26.21 | 23.76 | 29.49 |
| Ultralytics 官方 YOLO11n | 上一框匹配 | 34.86 | 867 | 32.14 | 26.80 | 38.97 |
| Ultralytics 官方 YOLO11n | 卡尔曼预测 | 36.33 | 607 | 32.96 | 26.79 | 40.96 |

除 IDSW 外按 0–100 显示。每个检测器的两个关联版本读取同一份缓存，逐帧框坐标与置信度逐项相同。HOTA 使用与轨迹 ID 有关的对齐来决定匹配，因此 DetA 仍可能略有差异。自训版在 13 序列的 IDSW 从 382 降到 179，在 11 序列却从 95 增到 99，HOTA 从 42.56 降到 41.07。 [逐序列指标和缓存哈希](results/video-perception/metrics.json)

![五个固定评估序列的检测与跟踪对照](results/video-perception/comparison.svg)

05、09 用于选择分数门槛和共用关联 IoU。本轮评估使用 02、04、10、11、13。02、11 是项目首次纳入的序列，04、10、13 曾用于第二轮公共检测框评估。两个检测器独立选出的分数门槛恰好都是 0.32，共用关联门槛 0.30，最多允许缺失 12 帧。 [开发选择明细](results/video-perception/selection.json) · [序列划分和候选配置](experiments/video_perception.json)

## 耗时

| 检测器与关联 | 检测中位数（ms/帧） | 关联中位数（ms/帧） | 流水线中位数（ms/帧） |
| --- | ---: | ---: | ---: |
| 自训 / 上一框 | 89.62 | 0.44 | 92.04 |
| 自训 / 卡尔曼 | 89.62 | 1.40 | 93.04 |
| 官方 / 上一框 | 90.38 | 0.56 | 92.92 |
| 官方 / 卡尔曼 | 90.38 | 1.91 | 94.40 |

硬件为 Intel Core i7-14650HX，ONNX Runtime 1.24.4 CPU 后端，推理输入 640×640。每份模型和视频预热 12 次。流水线按帧合计已实测的解码、检测和关联耗时，缓存读写、绘图及视频编码另计。后台还有 COCO GPU 训练，延迟反映这次机器负载下的实测。报告保留每阶段总秒数和 P95。 [计时范围](docs/video-perception.md)

另按下方复现命令从头处理 11 序列的前 120 帧。读取来源、初始化并生成检测缓存和轨迹文件共用时 **14.00 秒**，随后绘制并编码回放 **3.82 秒**，输出 596 条带轨迹 ID 的观察记录。 [端到端运行记录](results/video-perception/example_run.json)

## 逐帧失败案例

- **检测漏失后断轨。** 在 02 序列，自训模型与上一框关联给行人 17 在第 128 帧分配 ID 40。第 129–141 帧持续有真值，但得分达到 0.32 且与该真值 IoU 达到 0.50 的候选连续缺失 13 帧，超过 12 帧保留期。第 142 帧重新出现有效检测，置信度 0.330，真值 IoU 0.575，创建新 ID 43。
- **两人都有框，ID 仍串了。** 同一序列中，行人 2 第 19 帧为 ID 1。第 20 帧其框与真值 IoU 为 0.782，置信度 0.508，关联却选择了曾属于行人 8 的 ID 15，旧框到该检测框的匹配 IoU 是 0.807。此时行人 8 也有合格检测，并被标为 ID 6。

[逐帧证据与坐标](results/video-perception/cases_audit.json)

## 一条命令复现

先按说明安装 Python 依赖、准备视频并生成 COCO 自训权重。以下命令从本仓库运行，输出可直接打开的 H.264 回放、检测缓存、轨迹 JSONL 和耗时报告。 [准备步骤和完整评估命令](docs/video-perception.md)

```powershell
.\.venv\Scripts\python.exe perception.py --source data/MOT17-11-FRCNN-raw.mp4 --detector-project ../coco2017 --weights ../coco2017/runs/scale-small/weights/selected.onnx --reference-size 1920 1080 --threshold 0.32 --limit 120 --output results/quick-video
```

## 复试追问

1. 同一份检测缓存如何控制关联对照中的变量？为什么卡尔曼会降低 IDSW，却有时让 HOTA 或 IDF1 下降？
2. 一个框经过等比例缩放、填充和解码后，如何从 960×540 的预览栅格映射回 1920×1080 的标注栅格？
3. 怎样从第 129–141 帧的候选和第 20 帧的匹配日志，判断是检测阶段缺失还是关联选择错误？

## 实现与来源

Ultralytics 提供 YOLO11n 结构和官方权重，COCO 仓库提供本项目自训权重与 ONNX 坐标转换。MOTChallenge 提供序列与标注，TrackEval 负责标准指标。项目代码实现视频和图像输入、实验缓存、IoU、匈牙利匹配、卡尔曼关联、失败审计和回放。Codex 协助编写代码、运行实验和核验结果。
