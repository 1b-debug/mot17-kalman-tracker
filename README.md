# MOT17 行人跟踪与身份恢复

[版本记录与附件校验](CHANGELOG.md)

[轨迹保留期迁移到 KITTI 三维跟踪的结果](docs/transfer.md)

[技术报告](docs/report.md) · [36 秒中文演示](results/recovery.mp4) · [实验与复现](docs/recovery.md) · [逐序列结果](results/recovery/summary.json) · [代码](recovery.py)

## 行人重现时，最后一次看到的框能接回原 ID 吗？

在 MOT17 五段共 3,954 帧上复评。冻结公共 Faster R-CNN 框，先按卡尔曼预测框关联，再让未匹配的休眠轨迹用最后观测框重试。287 个低可见度缺口中，恢复原 ID 从 **65 增至 69**，错接从 97 降至 96。合并 HOTA 从 **46.190 到 46.206**，按未舍入值提高 0.0154 点，低于预先约定的 0.20 点。

![三个缺口中基线和末框重连的身份变化](results/recovery/timeline.svg)

13 序列 GT 72 从第 160 帧到第 162 帧，基线把 GT 73 用过的 ID 119 接给 GT 72，重连组保留 ID 115。中间帧可见度为 1.00，说明检测中断也会发生在可见目标上。两组各自编号。10 序列 GT 39 则出现相反效果，重连组发生换号。

用 Python 3.11 运行 `python report_recovery.py` 可核对公开计数与主判据。历史实验使用另一组检测器，指标分开解释。[冻结协议](experiments/recovery.md) · [来源和许可](LICENSE.md)

### 四帧演示

在 Python 3.11 隔离环境中，从仓库根目录运行。使用合成像素框，无需下载数据或权重。

```sh
python -m pip install -r requirements-recovery.txt
python demo_recovery.py
```

行人先向右移动 4 像素，第 3 帧没有检测，第 4 帧回到最后观测位置。输出按帧列出检测框对应的 ID。基线为 `[[1], [1], [], [2]]`，重连组为 `[[1], [1], [], [1]]`。若回来的是另一人，同样的重连就可能错接。七段 MOT17 视频均有使用历史，不能据此声称对未见视频泛化。

## 历史视频检测实验

把 [COCO 自训 YOLO11n](https://github.com/1b-debug/coco2017-scratch-detector) 和 MOT17 目标跟踪接起来。从视频或图像序列生成带置信度的检测框、带 ID 的轨迹和可播放的回放，并把检测缓存冻结下来，方便单独比较关联方法。

## 低分框能否维持原轨迹 ID

复评第三轮的 **5 段、3,954 帧**。二阶段关联让低分框续接轨迹，高分框优先匹配并负责建立新轨迹。相对只用高分框，HOTA 从 **26.21 升至 27.68**，漏检少 **3,829** 次，误检多 **4,525** 次，ID 切换多 **51** 次。相对直接降阈值，二阶段少 **5,585** 次误检和 **908** 次 ID 切换，同时多漏 **1,910** 次。

![低分框维持 ID 和关联到另一人的 14 秒并排演示](results/low-score/demo.svg)

[本地演示文件](results/low-score/demo.svg) · [直接播放演示](https://raw.githubusercontent.com/1b-debug/mot17-kalman-tracker/main/results/low-score/demo.svg) · [关联入口](perception.py) · [完整指标](results/low-score/evaluation.json) · [开发集选择](results/low-score/development.json) · [固定配置和哈希](results/low-score/frozen.json) · [复现](docs/low-score.md)

| 固定评估 | IDF1 | IDSW | HOTA | DetA | AssA | 误检 | 漏检 | 低分续接 / 建轨 | 关联中位数 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A · 只用高分框 | 27.83 | 1,014 | 26.21 | 23.76 | 29.49 | 6,364 | 69,500 | 0 / 0 | 1.19 / 3.19 ms |
| B · 直接降阈值 | 26.85 | 1,973 | 25.37 | 26.47 | 25.20 | 16,474 | 63,761 | 14,448 / 2,051 | 1.93 / 4.22 ms |
| C · 二阶段关联 | 30.10 | 1,065 | 27.68 | 25.94 | 30.28 | 10,889 | 65,671 | 8,791 / 0 | 1.57 / 3.47 ms |

低分续接指匹配到了既有预测 ID，仍可能续错人。04 序列第 221 帧，置信度 **0.254** 的框以 **0.856** 的预测 IoU 接住 GT 71 的 ID 37，基线漏掉中间 7 帧并换了 ID。02 序列第 17 帧，置信度 **0.309** 的框以 **0.932** 的预测 IoU，把前一帧属于 GT 8 的 ID 15 接到 GT 2。 [并排逐帧证据](results/low-score/cases.json) · [指标图](https://raw.githubusercontent.com/1b-debug/mot17-kalman-tracker/main/results/low-score/comparison.svg)

本项目沿用已有的卡尔曼框预测、IoU 门限与匈牙利分配，借鉴 BYTE 的高分优先和低分续接。两阶段均以几何 IoU 作相似度，使用相同的 0.30 门槛和现有 12 帧寿命窗口，检测器为自训 YOLO11n。论文的 ByteTrack 系统使用 YOLOX，在 MOT17 实验中保留丢失轨迹 30 帧。BYTE 上层方法也允许第一阶段使用外观特征。本轮的两阶段规则、诊断和演示由项目实现。 [ByteTrack 论文第 3 节](https://arxiv.org/html/2110.06864v3#S3)

## 第三轮 · 检测器与关联方法对照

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

Ultralytics 提供 YOLO11n 结构和官方权重，COCO 仓库提供本项目自训权重与 ONNX 坐标转换。MOTChallenge 提供序列与标注，TrackEval 负责标准指标。项目代码实现视频和图像输入、实验缓存、IoU、匈牙利匹配、卡尔曼关联、失败审计和回放。
