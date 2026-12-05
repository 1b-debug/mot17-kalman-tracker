# MOT17 低分框二阶段关联复现

三组固定 COCO 二轮自训 YOLO11n、640 输入、行人候选框、标注和 TrackEval 设置。高分为 `score >= 0.32`，低分区间为 `0.20 <= score < 0.32`。A 只给关联与建轨提供高分框。B 把两个分数区间一起送入单阶段关联和建轨。C 先让高分框竞争所有在寿命窗口内的轨迹，再把低分框分配给剩下的既有轨迹。C 的轨迹都曾由高分框建轨，低分续接可以刷新最后观察帧。两阶段共用一次卡尔曼预测和 0.30 IoU 门槛，允许最多 12 个完整缺失帧。只有匹配或建轨的实际检测框会输出。

## 环境及输入

按[视频感知复现](video-perception.md)创建 Python 3.11 环境并安装 `requirements-video.txt`。原始视频和标注由 `prepare_data.py` 从 MOTChallenge 下载。自训 ONNX 来自 COCO 项目的第二轮 2,400 图模型，保存在 `../coco2017/runs/scale-small/weights/selected.onnx`。本次确切权重哈希为 `68cde95ba7c0ffae44ea5c6b2b114d87bb7d2c632a692dee3ea9b8f662773df1`。 [MOTChallenge](https://motchallenge.net/data/MOT17/) · [生成自训权重](https://github.com/1b-debug/coco2017-scratch-detector/blob/main/docs/scale-protocol.md)

第三轮缓存由 ONNX Runtime 1.24.4 CPU 后端生成，保留到 0.001，原类别 NMS IoU 0.70，每帧最多 300 框后提取行人类。缓存用标注参考栅格的 `xywh`，帧号从 1 开始。五个评估序列的缓存、标注和权重哈希与第三轮一致，A 的各序列及合并指标逐项一致。七份缓存原始建立用时合计约 **7 分 56 秒**，含各序列 12 次预热，使用 Intel Core i7-14650HX，ORT 使用 4 个算子内线程。 [冻结配置与七序列输入哈希](../results/low-score/frozen.json)

## 120 帧短复现

准备 MOT17-11-FRCNN 和自训 ONNX 后，在 MOT 项目目录执行。

```powershell
.\.venv\Scripts\python.exe perception.py --source data/MOT17-11-FRCNN-raw.mp4 --weights ../coco2017/runs/scale-small/weights/selected.onnx --reference-size 1920 1080 --association kalman_two_stage --threshold 0.32 --low-threshold 0.20 --limit 120 --output results/low-score-quick
```

输出包括 `detections.jsonl` 缓存、`tracks.jsonl` 轨迹、`matches.jsonl` 逐帧匹配记录和 `replay.mp4`。匹配日志包含检测框、分数、预测 ID、预测框 IoU、匹配阶段与轨迹状态。建轨为 `created`，相邻帧续接为 `continued`，隔帧续接为 `reacquired`。有检测帧保留每个实际输出的观测，未输出的帧保留空列表。原命令的默认卡尔曼模式、图像目录、公共检测框和缓存入口仍可用。 [干净环境运行记录](../results/low-score/example_run.json)

## 完整评估、逐帧证据和演示

```powershell
.\.venv\Scripts\python.exe prepare_data.py --sequences MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN
.\.venv\Scripts\python.exe evaluate_low_score.py --output results/low-score-reproduction
.\.venv\Scripts\python.exe low_score_cases.py --results results/low-score-reproduction
.\.venv\Scripts\python.exe report_low_score.py --results results/low-score-reproduction
```

存在第三轮缓存时复用，否则在新的输出目录中重建。可以用 `--cache` 指定输入缓存目录。缓存文件哈希也覆盖计时字段，重建后计时和文件哈希会变化。开发候选结果按阈值保存，完整的预测和逐帧匹配日志留在本地输出目录的 `work/`。重复执行时，脚本使用已完成且输入签名匹配的产物。

05 和 09 延续第三轮的开发用途。开发集保留分数直方图和 0.12、0.20、0.26、0.28 的候选结果。按 C 的合并 HOTA 选低分门槛，平分优先较高门槛，B 使用同一个值。02、11 自第三轮起参与固定评估，04、10、13 在第二轮公共框实验也评估过。全都来自 MOT17 有公开标注的训练划分，本次结果描述的是既有序列复评。 [开发报告](../results/low-score/development.json) · [逐序列评估](../results/low-score/evaluation.json)

开发扫参关联与 TrackEval 共 **27.20 秒**，固定评估关联与 TrackEval 共 **37.11 秒**，含预测文本写入。报告的中位数和 P95 逐帧计入筛框、预测、匹配和 ID 更新，排除检测、缓存读写、诊断日志及回放。使用 TrackEval 1.3.0 默认 MOT17 行人预处理，误检、漏检和 ID 切换来自 CLEAR，IDF1 来自 Identity，HOTA/DetA/AssA 按默认定位阈值网格聚合。低分续接和低分建轨数在 TrackEval 清理之前统计。

逐帧诊断用独立的 IoU 0.50 一对一匹配确认预测在该帧最可能对应哪个有效行人标注。逐例证据同时列出标注框 IoU 和预测关联 IoU。橙色虚线表示低分观测或低分候选，灰色点线表示标注框。14 秒并排演示只显示这两段案例的框和 ID，通过裁剪和慢放方便观察。 [逐帧证据](../results/low-score/cases.json) · [直接播放演示](https://raw.githubusercontent.com/1b-debug/mot17-kalman-tracker/main/results/low-score/demo.svg)
