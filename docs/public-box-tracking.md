# MOT17 公共检测框跟踪实验

[返回视频感知首页](../README.md)

固定输入 Faster R-CNN 公共检测框，对比上一观测框匹配与卡尔曼预测后匹配。以原先的 05、09 为开发序列，冻结关联规则后在 **04、10、13 共 2,454 帧**上运行。无人工漏检时，卡尔曼把合并 IDF1 从 **51.89 提高到 54.45**，ID 切换从 **1,095 降到 776**。其中 13 序列 IDF1 提高 11.04 点，04 只提高 0.55 点。

![逐序列 IDF1 与 ID 切换随观测随机删减概率的变化](../results/generalization/dropout.svg)

[复现命令](#复现) · [逐序列及逐种子原始指标](../results/generalization/metrics.json) · [固定实验配置](../experiments/generalization.json)

## 跨序列实测

| 序列 | 帧数 | 上一框 IDF1 | 卡尔曼 IDF1 | 上一框 IDSW | 卡尔曼 IDSW |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOT17-04-FRCNN | 1,050 | 56.83 | 57.38 | 72 | 71 |
| MOT17-10-FRCNN | 654 | 43.26 | 45.16 | 364 | 326 |
| MOT17-13-FRCNN | 750 | 42.35 | 53.39 | 659 | 379 |
| TrackEval 合并 | 2,454 | 51.89 | 54.45 | 1,095 | 776 |

两个版本使用相同的检测得分下限 0.50、关联 IoU 门槛 0.30、最多缺失 12 帧。实验按帧逐框验证输出几何一致。卡尔曼预测只用于匹配，未观测帧不会输出预测框。汇总采用 TrackEval 的 CLEAR 和 Identity 指标，IDF1 以百分制显示。这三段来自 MOT17 有公开标注的 `train` 划分。

在保留框上按 10%、25%、45% 的概率模拟随机漏失，每档跑 3 个固定种子。对同一序列和种子，较高档沿用较低档的删框并继续删减。图中曲线为种子均值，阴影为最小至最大值。在 25% 档，卡尔曼的 IDF1 平均提升分别为 0.72、3.05 和 15.46 点。04 在 45% 档的种子 2027 下，两者 IDSW 相同。随机删框衡量独立漏失下的表现，真实遮挡会造成更长、成段的漏检。

## 两个案例

- **漏检后恢复同一 ID。** 10 序列 10% 档、种子 2026。真实行人 8 在 26 帧由两种方法关联到 ID 10。27 帧删框前与真值最佳 IoU 是 0.88，删框后是 0.18。28 帧卡尔曼仍关联到 ID 10，上一框版本生成了 ID 39。
- **一个跟踪 ID 转到了另一名行人。** 10 序列原始检测。卡尔曼的 ID 15 在第 3 帧匹配行人 28，到了第 7 帧匹配行人 27。行人 27 第 6 帧在两种方法中都是 ID 18。第 7 帧上一框仍保留 ID 18，卡尔曼转为 ID 15。案例使用逐帧 IoU 0.50 对齐，逐帧框坐标与 IoU 可查。 [案例原始数值](../results/generalization/metrics.json)

## 复现

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

完整实验只需官方标注与公共检测框。各次试验的 MOT 格式轨迹生成在 `results/generalization/raw/`。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py --labels-only --sequences MOT17-04-FRCNN MOT17-10-FRCNN MOT17-13-FRCNN
.\.venv\Scripts\python.exe evaluate_generalization.py
.\.venv\Scripts\python.exe plot_generalization.py
```

## 复试追问

1. 两版输出的框坐标和数量一样，为什么 IDF1 和 IDSW 可以差很多？
2. 卡尔曼为何能在第 27 帧没有合格检测的情况下保住原 ID？请指出更新状态、预测和匹配发生的顺序。
3. 第 7 帧 ID 15 转到另一人时，为什么恒速位置预测可能误导 IoU 匹配？从诊断里的框坐标和重叠出发，如何设计实验验证外观特征是否有帮助？

## 首轮开发序列实验

### 首轮复现与演示

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe run_tracking.py --limit 40 --no-video --output results/smoke
.\.venv\Scripts\python.exe run_tracking.py
```

完整运行会生成 `results/videos/MOT17-05-FRCNN.mp4` 与 `results/videos/MOT17-09-FRCNN.mp4`。左侧使用上一观测框，右侧使用卡尔曼预测，框旁显示跟踪 ID，脚部短线表示最近 20 个观测点。运行还会在相同目录生成选中案例的并排帧。视频由 MOTChallenge 官方片段生成，按上面的命令在本地复现。

输入为 MOT17 训练划分中两段带标注的视频和该基准提供的 Faster R-CNN 公共检测。05 为移动平台街景，837 帧，14 fps。09 为低角度行人街景，525 帧，30 fps。两组都使用得分至少 0.50 的检测、0.30 的关联 IoU 门槛，允许缺失 12 帧。卡尔曼状态包含框中心、宽高及每帧变化率。新 ID 从每个序列的第一帧单独编号。

### 首轮实测

| 序列 | 上一框 IDF1 | 卡尔曼 IDF1 | 上一框 ID 切换 | 卡尔曼 ID 切换 |
| --- | ---: | ---: | ---: | ---: |
| MOT17-05-FRCNN | 54.67 | 57.02 | 76 | 47 |
| MOT17-09-FRCNN | 51.64 | 56.57 | 31 | 31 |
| TrackEval 合并（1,362 帧） | 53.33 | 56.82 | 107 | 78 |

加入预测后，合并 IDF1 提升 3.49 点，ID 切换减少 29 次。09 的 IDF1 提升，切换次数仍为 31。发布的 [metrics.json](../results/metrics.json) 保留两段检测文件哈希、逐序列指标和案例帧。IDF1 按 0–100 显示，合并值由 TrackEval 汇总。

### 遮挡案例

09 序列的真实行人 12 在第 215 帧的标注可见度为 0，与另一人的框 IoU 为 0.58。第 219 帧重新有同类匹配，可见度为 0.67。两帧之间，卡尔曼版本在案例诊断里从 ID 6 变为 21，上一框版本仍为 6。回放中可对照 `MOT17-09-FRCNN-case-0215.jpg` 和 `MOT17-09-FRCNN-case-0219.jpg`。这个样例说明在行人重叠时，单靠位置预测和 IoU 仍可能改变身份。案例根据逐帧同类 IoU 0.50 对齐，汇总指标使用 TrackEval 的完整 MOT17 规则。

结果仅覆盖两段有标签的序列。实现使用图像平面恒速模型，没有外观特征和相机运动补偿。漏检期间轨迹用于后续关联，视频只画当帧有检测的框。

## 实现与来源

项目内实现 IoU、用对偶势与增广路径求解的匈牙利算法、卡尔曼预测与更新、轨迹生命期和双栏视频。TrackEval 计算官方指标，NumPy 计算矩阵，OpenCV 和 FFmpeg 处理视频。Codex 协助编写代码、运行对照、验证报告和整理文档。数据和检测框由 MOTChallenge 提供，本仓库发布代码和汇总结果。

[MOT17 官方档案](https://motchallenge.net/data/MOT17/) · [官方标签压缩包](https://motchallenge.net/data/MOT17Labels.zip) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

### 首轮面试追问

1. `associate` 为什么给低于门槛的配对加大代价？匹配后丢弃这类配对，对有效匹配数量有什么影响？
2. `BoxKalman` 的转移矩阵中哪个块把速度加到位置？为什么匹配之前预测，拿到检测之后再更新？
3. `Tracker.step` 为什么让两个版本只输出当帧检测框？怎样从 09 的第 215 和 219 帧解释其 ID 交换？
