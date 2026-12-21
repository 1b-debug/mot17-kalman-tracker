# 离线视频感知复现

只需重绘历史指标图时，安装 `requirements-recovery.txt` 中的依赖并运行 `python report_video.py --plot-only`。逐帧回放另需下述检测缓存。

项目分两步。先从视频或按文件名自然排序的图像目录取帧，把行人框和置信度存入统一缓存，再按同一列表运行关联。只改变关联方式时，可以复用缓存。公开检测框入口 `run_tracking.py` 继续可用，`perception.py --public-detections` 也支持把 MOT 检测文件转成同格式的缓存。

## 环境、视频和权重

示例将两个 GitHub 仓库克隆到同一父目录。在 MOT 项目目录用 Python 3.11 创建虚拟环境。

```powershell
git clone https://github.com/1b-debug/coco2017-scratch-detector.git coco2017
git clone https://github.com/1b-debug/mot17-kalman-tracker.git
Set-Location mot17-kalman-tracker
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-video.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe prepare_data.py --sequences MOT17-11-FRCNN
```

自训模型使用 COCO 项目第二轮 2,400 张图训练选出的 `runs/scale-small/weights/selected.onnx`。在 COCO 项目目录按完整流程生成它，用 `export_model.py` 生成 `weights/yolo11n.onnx` 官方参考权重。评估报告记录两份模型的确切 SHA-256。 [COCO 环境和权重来源](https://github.com/1b-debug/coco2017-scratch-detector/blob/main/docs/scale-protocol.md)

## 单条命令跑通视频

```powershell
.\.venv\Scripts\python.exe perception.py --source data/MOT17-11-FRCNN-raw.mp4 --detector-project ../coco2017 --weights ../coco2017/runs/scale-small/weights/selected.onnx --reference-size 1920 1080 --threshold 0.32 --limit 120 --output results/quick-video
```

输出包含 `detections.jsonl`、`tracks.jsonl`、`replay.mp4` 和 `run.json`。若换成图像目录，使用 `--source <图像目录> --fps 30`。缓存以 1 为首帧，使用参考图像左上角和宽高的像素表示，输入尺寸、解码尺寸和参考尺寸分别记录。复用时传相同的 `--source`、`--reference-size` 和原文件 `--cache`，指定新的 `--output` 及 `--association`。输入图像或模型发生变化时，应使用新的缓存路径。

## 五序列 2×2 实验

```powershell
.\.venv\Scripts\python.exe prepare_data.py --sequences MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN
.\.venv\Scripts\python.exe evaluate_video.py --detector-project ../coco2017
.\.venv\Scripts\python.exe video_cases.py
.\.venv\Scripts\python.exe report_video.py
```

05、09 沿用早期开发用途。本轮只在这两段视频用逐帧 IoU 0.50 的检测 F1 选每个检测器的分数门槛，用两种检测器和两种关联的平均开发 HOTA 选一个共用关联 IoU 门槛。两个分数门槛恰好均为 0.32，共用关联门槛为 0.30，最大允许缺失 12 帧。02、11 此前未参与本项目的实验，04、10、13 曾用于第二轮公共检测框的跨序列评估。这五段都来自 MOT17 官方训练划分，公开可取得标注。 [固定协议](../experiments/video_perception.json)

使用 MOTChallenge 提供的官方压缩预览视频。两个模型各自完成原有类别的预测和去重，跟踪阶段只接收 `person`。解码后常见尺寸为 960×540，与对应标注的 1920×1080 等比例，05 为 640×480。脚本先检查逐序列帧数、帧率和长宽比例，再将预测框乘回标注的栅格坐标。TrackEval 评估 IDF1、IDSW，以及 HOTA、DetA 和 AssA。 [MOT17 数据与官方预览](https://motchallenge.net/data/MOT17/) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

每个模型和视频预热 12 次。检测计时包含缩放与填充、ONNX 推理、筛框与坐标恢复，关联计时包含阈值过滤、预测、匹配和 ID 更新。2×2 报告中的流水线核心耗时是同一帧的解码、检测、关联实测值之和，缓存写入、绘图和视频编码另计。单条命令额外记录生成缓存及轨迹的真实墙钟时间和回放编码时间。

原始视频和大型权重保存在本地。公开播放图只绘制本项目计算出的观察框和轨迹 ID，采用标注坐标，素材来源标为 MOTChallenge。逐帧失败报告含编号、置信度、像素坐标和 IoU，便于对照本地视频。
