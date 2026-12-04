# MOT17 多目标跟踪

固定输入 Faster R-CNN 检测框，比较直接拿上一观测框匹配与先用卡尔曼滤波预测再匹配。两个版本在同一帧输出相同的检测框，实验测量的是轨迹 ID 连续性。

## 复现与演示

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe run_tracking.py --limit 40 --no-video --output results/smoke
.\.venv\Scripts\python.exe run_tracking.py
```

完整运行会生成 `results/videos/MOT17-05-FRCNN.mp4` 与 `results/videos/MOT17-09-FRCNN.mp4`。左侧使用上一观测框，右侧使用卡尔曼预测，框旁显示跟踪 ID，脚部短线表示最近 20 个观测点。运行还会在相同目录生成选中案例的并排帧。视频由 MOTChallenge 官方片段生成，按上面的命令在本地复现。

输入为 MOT17 训练划分中两段带标注的视频和该基准提供的 Faster R-CNN 公共检测。05 为移动平台街景，837 帧，14 fps。09 为低角度行人街景，525 帧，30 fps。两组都使用得分至少 0.50 的检测、0.30 的关联 IoU 门槛，允许缺失 12 帧。卡尔曼状态包含框中心、宽高及每帧变化率。新 ID 从每个序列的第一帧单独编号。

## 实测

| 序列 | 上一框 IDF1 | 卡尔曼 IDF1 | 上一框 ID 切换 | 卡尔曼 ID 切换 |
| --- | ---: | ---: | ---: | ---: |
| MOT17-05-FRCNN | 54.67 | 57.02 | 76 | 47 |
| MOT17-09-FRCNN | 51.64 | 56.57 | 31 | 31 |
| TrackEval 合并（1,362 帧） | 53.33 | 56.82 | 107 | 78 |

加入预测后，合并 IDF1 提升 3.49 点，ID 切换减少 29 次。09 的 IDF1 提升，切换次数仍为 31。发布的 [metrics.json](results/metrics.json) 保留两段检测文件哈希、逐序列指标和案例帧。IDF1 按 0–100 显示，合并值由 TrackEval 汇总。

### 遮挡案例

09 序列的真实行人 12 在第 215 帧的标注可见度为 0，与另一人的框 IoU 为 0.58。第 219 帧重新有同类匹配，可见度为 0.67。两帧之间，卡尔曼版本在案例诊断里从 ID 6 变为 21，上一框版本仍为 6。回放中可对照 `MOT17-09-FRCNN-case-0215.jpg` 和 `MOT17-09-FRCNN-case-0219.jpg`。这个样例说明在行人重叠时，单靠位置预测和 IoU 仍可能改变身份。案例根据逐帧同类 IoU 0.50 对齐，汇总指标使用 TrackEval 的完整 MOT17 规则。

结果仅覆盖两段有标签的序列。实现使用图像平面恒速模型，没有外观特征和相机运动补偿。漏检期间轨迹用于后续关联，视频只画当帧有检测的框。

## 实现与来源

项目内实现 IoU、用对偶势与增广路径求解的匈牙利算法、卡尔曼预测与更新、轨迹生命期和双栏视频。TrackEval 计算官方指标，NumPy 计算矩阵，OpenCV 和 FFmpeg 处理视频。Codex 协助编写代码、运行对照、验证报告和整理文档。数据和检测框由 MOTChallenge 提供，本仓库发布代码和汇总结果。

[MOT17 官方档案](https://motchallenge.net/data/MOT17/) · [官方标签压缩包](https://motchallenge.net/data/MOT17Labels.zip) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

## 面试追问

1. `associate` 为什么给低于门槛的配对加大代价？匹配后丢弃这类配对，对有效匹配数量有什么影响？
2. `BoxKalman` 的转移矩阵中哪个块把速度加到位置？为什么匹配之前预测，拿到检测之后再更新？
3. `Tracker.step` 为什么让两个版本只输出当帧检测框？怎样从 09 的第 215 和 219 帧解释其 ID 交换？
