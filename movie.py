"""用公开汇总中的三个事件和五段合并指标绘制无声视频。"""

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent / "results"
record = json.loads((ROOT / "recovery/summary.json").read_bytes())["eval"]
paper, muted, grid = "#f4f7fa", "#adbed4", "#29415d"
amber, mint = "#fcb36b", "#63e1d1"


@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.environ.get("CJK_FONT", "msyh.ttc"), size)


def frame(n):
    im = Image.new("RGB", (1280, 720), "#0e2036")
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=28, color=paper, anchor="lm"):
        f = font(size)
        a, b, c, e = d.textbbox((x, y), s, font=f, anchor=anchor)
        assert 0 <= a < c <= 1280 and 0 <= b < e <= 720
        d.text((x, y), s, font=f, fill=color, anchor=anchor)

    scene, t = divmod(n, 60)
    label(
        64,
        54,
        "MOT17    /    行人身份恢复      ·      公共 Faster R-CNN 检测",
        23,
        muted,
    )
    label(1216, 54, f"0{scene + 1}    /    06", 23, mint, "rm")
    title = [
        "行人重新出现，跟踪器还认得他吗？",
        "接回原编号  ·  连续漏掉八帧之后",
        "换了编号  ·  重连也会带来损失",
        "错接他人  ·  可见时也会漏检",
        "287 个低可见度缺口，净多恢复 4 次",
        "整体收益未达到预设门槛",
    ][scene]
    label(64, 130, title, 43)
    if scene == 0:
        for j, (key, val) in enumerate(
            [
                ("固定输入", "检测分数 ≥ 0.50     /     轨迹保留 12 帧"),
                ("基线", "卡尔曼预测框与检测框重叠度 ≥ 0.30 才能匹配"),
                ("末框重连", "对剩余检测，用休眠轨迹的最后观测框再试一次"),
            ]
        ):
            y = 263 + j * 113
            d.line((64, y + 52, 1216, y + 52), fill=grid, width=2)
            label(64, y, key, 32, [muted, amber, mint][j])
            label(300, y, val, 31)
        caption = "重试要求交并比至少为 0.50。下面按帧号回看三个实际缺口。"
    elif scene < 4:
        case = record["cases"][["gain", "loss", "same_vs_transfer"][scene - 1]]
        a, b = case["before"], case["after"]
        label(
            64,
            212,
            f"{case['sequence']}    /    标注行人 {case['gt']}    /    最低可见度 {case['min_visibility']:.2%}",
            26,
            muted,
        )
        label(345, 292, f"第 {a} 帧", 25, muted, "mm")
        label(710, 292, f"中断 {b - a - 1} 帧", 25, muted, "mm")
        label(1075, 292, f"第 {b} 帧", 25, muted, "mm")
        for j, (key, name, color) in enumerate(
            [("base", "基线", amber), ("relink", "末框重连", mint)]
        ):
            y = 378 + j * 127
            label(64, y, name, 32, color)
            row = case[key]
            label(345, y, f"ID {row['before_id']}", 36, paper, "mm")
            d.line((455, y, 965, y), fill=grid, width=4)
            for i in range(1, b - a):
                x = 455 + 510 * i / (b - a)
                d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=muted)
            d.line((455, y, 455 + 510 * min(1, t / 25), y), fill=color, width=5)
            if t >= 25:
                label(1075, y, f"ID {row['after_id']}", 36, color, "mm")
        caption = [
            "编号只在各自方法内比较。基线换号，末框重连接回了原来的 43 号。",
            "基线保留了 54 号，重连组却从 50 号换成了 57 号。",
            "基线接来的 119 号此前属于行人 73。这个缺口不计入低可见度组。",
        ][scene - 1]
    else:
        scores = record["scores"]
        gaps = record["gaps"]["COMBINED_SEQ"]["low_visibility"]["outcomes"]
        cols = (
            ["原编号", "换号", "错接"] if scene == 4 else ["身份切换", "IDF1", "HOTA"]
        )
        for x, col in zip([400, 740, 1080], cols):
            label(x, 255, col, 28, muted, "mm")
        for j, (key, name, color) in enumerate(
            [("base", "基线", amber), ("relink", "末框重连", mint)]
        ):
            row = scores[key]["COMBINED_SEQ"]
            vals = (
                [gaps[key][k] for k in ("same", "changed", "transfer")]
                if scene == 4
                else [row["IDSW"], 100 * row["IDF1"], 100 * row["HOTA"]]
            )
            y = 347 + j * 122
            label(64, y, name, 32, color)
            for x, v in zip([400, 740, 1080], vals):
                label(
                    x, y, str(v) if isinstance(v, int) else f"{v:.3f}", 42, color, "mm"
                )
                d.line(
                    (x - 95, y + 43, x - 95 + 190 * min(t / 30, 1), y + 43),
                    fill=color,
                    width=3,
                )
        label(
            64,
            565,
            "缺口内最低可见度 < 0.50，仅作为遮挡的近似指标。"
            if scene == 4
            else "五段共 3,954 帧    /    HOTA 增加 0.0154 点，预设门槛为 0.20 点。",
            25,
            muted,
        )
        caption = (
            "两组都没有抑制端点输出。错接少了 1 次，换号少了 3 次。"
            if scene == 4
            else "七段视频均有使用历史。结果不能说明对未见视频也有效。"
        )
    d.line((64, 606, 1216, 606), fill=grid, width=2)
    label(64, 651, caption, 28)
    d.line((0, 715, 1280 * (n + 1) / 360, 715), fill=mint, width=8)
    return im


if __name__ == "__main__":
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(ROOT / "recovery.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for n in range(360):
            proc.stdin.write(frame(n).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("视频编码失败")
