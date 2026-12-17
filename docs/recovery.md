# MOT17 检测缺口与身份恢复 · Detection gaps and identity recovery

[中文首页](../README.md) · [English](../README.en.md) · [Protocol](../experiments/recovery.md) · [Measurements](../results/recovery/summary.json) · [Source hashes](../experiments/recovery-inputs.json)

## 数据与结论 · Scope

使用 MOT17 公共 Faster R-CNN 检测，固定分数至少 0.5、宽高为正。05/09 共 1,362 帧用于开发，02/04/10/11/13 共 3,954 帧仅复评。七段都有使用历史。没有将同一视频的多个检测器版本拆开。每段新建跟踪器，输入只含帧号和检测框。所有方法运行后再读 GT 做归因。无外观、无训练。正式协议、代码与依赖冻结于 `0313c5c551aca9097c7de70024153b6a7b67e02a`。

MOT17 public Faster R-CNN detections with positive area and score ≥0.5 are held fixed. Sequences 05/09 (1,362 development frames) and 02/04/10/11/13 (3,954 reevaluation frames) have prior use. No video crosses splits via another detection variant. The online tracker sees frame numbers and rectangles. GT attribution follows the six runs on each sequence. No learned appearance or retraining.

|策略 / Policy|HOTA|IDF1|IDSW|Frag|FP|FN|原 ID / same|换号 / changed|错接 / transfer|抑制 / suppressed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|base|46.190|51.908|908|966|1,759|48,455|65|125|97|0|
|age|46.906|53.389|885|965|1,759|48,455|91|97|99|0|
|confirm|46.074|51.935|734|884|1,427|49,123|59|31|78|119|
|priority|46.306|51.986|826|964|1,759|48,455|63|133|91|0|
|relink|46.206|51.967|894|966|1,759|48,455|69|122|96|0|
|joint|47.279|54.132|605|897|1,463|49,063|95|29|83|80|

前六项是 TrackEval 1.3.0 合并指标，HOTA 和 IDF1 乘 100。后四项是同一批 287 个低可见度缺口的互斥计数。开发集主对照 ΔHOTA −0.1079 点，错接增加 1 次。复评 ΔHOTA +0.0154 点，错接减少 1 次。两者均未达到预注册的 +0.20 点且错接不增加。探索性组合得到较高 HOTA，但 80 次抑制会减少可观察的换号。仅延长寿命会多接回 26 次原 ID，也多错接 2 次。无统计显著性主张。

The first six metrics use TrackEval 1.3.0 combined results, HOTA and IDF1 on a 0–100 scale. The last four fields partition 287 shared low-visibility gaps. The relink comparison missed the +0.20-point HOTA threshold with no extra transfers in both splits. Development changed by −0.1079 points and +1 transfer. Reevaluation changed by +0.0154 points and −1 transfer. Exploratory joint control suppressed 80 endpoints, reducing opportunities to observe switches. Longer retention alone recovered 26 more original IDs at the cost of 2 extra transfers. No significance claim.

![Matched endpoints](../results/recovery/timeline.svg)

02 序列 GT 57 第 359–368 帧中断 8 帧，最低可见度 0.19048。基线 44→75，重连 43→43。10 序列 GT 39 第 45–49 帧基线 54→54，重连 50→57。13 序列 GT 72 第 160–162 帧基线 153→119，119 上次属于 GT 73，重连 115→115。末例可见度 1.00。编号仅在组内比较。按低可见度优先、序列、返回帧和 GT 排序，分别取首次增益、退化和直接错接对照。

The figure shows the first gain, loss and same-versus-transfer pair, prioritizing low visibility and then sequence, return frame and GT. In sequence 02 the gap lasts eight frames with minimum visibility 0.19048. Sequence 10 shows a failure. The contrasting outcomes in sequence 13 occur at visibility 1.00. IDs are method-local.

## 数学与算法 · Methods

State / 状态为 $x=(c_x,c_y,w,h,\dot c_x,\dot c_y,\dot w,\dot h)$，单位为像素与像素每帧。按 [BoxKalman](../tracker.py) 做恒速预测与更新。以 $C_{ij}=1-\mathrm{IoU}(b_i^-,d_j)$ 最小化匹配代价，未达 0.30 的边代价设为 $1+\max(m,n)$。合法边代价均在 [0,1]，因此损失一条合法边的惩罚大于所有合法边之和。用 SciPy 分配，再删去非法边。用自写匈牙利算法核对合法边数与代价，允许并列最优。

A constant-velocity Kalman model predicts box centres and sizes in pixels per frame. The sentinel cost exceeds the maximum possible sum of feasible costs, so assignment prioritizes admissible cardinality before total IoU. SciPy is checked against the local Hungarian implementation on rectangular, tied and empty matrices.

- **base** · 第一次命中即输出，连续缺失超过 12 帧删除。Emit on the first hit and delete after more than 12 misses.
- **age** · 改为 24 帧。同一帧数在不同帧率下对应不同秒数。Retain up to 24 missed frames. Real duration varies with frame rate.
- **confirm** · 累计命中两次才输出。Require two cumulative hits.
- **priority** · 先分配上一帧命中者。Prioritize recently matched tracks.
- **relink** · 休眠且本轮未匹配的轨迹用最后观测框重试剩余检测，要求 IoU ≥0.50。Retry unmatched dormant tracks with the last observed rectangle at IoU ≥0.50.
- **joint** · 同时使用四个改动。Combine all four switches.

诊断独立于 TrackEval 预处理。对有效行人 GT 与原始筛选框做每帧一对一 IoU ≥0.50 匹配。一个 GT 的连续两次匹配之间若有 1–24 帧未匹配，且每帧 GT 有效，形成共同缺口。最低可见度小于 0.5 作为遮挡代理，截断也会影响这个值。端点未输出记抑制，返回 ID 上次匹配其他 GT 记错接，否则比较 ID 是否相同。恢复率为原 ID 次数除以全部合格缺口。

The diagnostic independently pairs marked class-1 GT and screened boxes at IoU ≥0.50. Consecutive matches separated by 1–24 missed frames qualify only with valid GT throughout. Minimum intervening visibility below 0.5 is a proxy affected by truncation. Missing endpoint output takes precedence, then transfer to a previously different owner, then equality of endpoint IDs. Divide same-ID counts by all eligible gaps.

## 复现 · Reproduction

Python 3.11 on Windows x64, CPU i7-14650HX. Run at the repository root in an isolated environment. The short command checks aggregate arithmetic and the decision rule. Rebuilding from raw inputs reruns association and TrackEval. Each output path must be new. The download retrieves labels and public detections only. If a file is absent, restore its exact ZIP member and rerun with a fresh output directory. Use the frozen commit if the source hashes differ.

在仓库根目录使用 Python 3.11 隔离环境。第一条命令仅复算计数与判据。完整流程重新运行关联与评估。新建输出目录，缺失数据时重新提取对应 ZIP 成员；输入哈希不符时核对冻结版本。

```sh
python report_recovery.py
python -m pip install -r requirements-recovery.txt
python -m pytest -q tests
python prepare_data.py --data data --labels-only --sequences MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN
python study_recovery.py dev data results/local-dev
python study_recovery.py eval data results/local-eval
python report_recovery.py --runs results/local-dev results/local-eval --output results/local-summary.json
python draw_recovery.py
```

实测只含每帧关联，跳过前 10 帧，单进程。重连组五段 P50 范围 0.576–2.206 ms，P95 范围 1.048–3.659 ms，排除检测、文件和评测。公开 JSON 含每段冷启动、耗时、输入与输出哈希、逐序列指标、全部缺口和低可见度子集计数。原始框及逐帧日志按步骤本地再生成。

One CPU process, association only, ten warm-up frames. Per-sequence relink P50 ranges from 0.576 to 2.206 ms, P95 from 1.048 to 3.659 ms. Detection, I/O and evaluation are excluded. Public JSON includes cold calls, per-sequence scores, counts over all gaps and low visibility, and input/output hashes. Rebuild the raw traces locally.

Codex 在既有跟踪器上实现本轮策略、生命周期、实测、重算与文档。第三方和项目实现范围见 [许可与来源](../LICENSE.md)。Codex extended the existing tracker and executed, checked and documented the study. See [provenance](../LICENSE.md).
