"""绘制低分关联对照和案例。"""

from argparse import ArgumentParser
import json
from pathlib import Path

from score_svg import save_chart
import matplotlib.pyplot as plt
import numpy as np

from evaluate_low_score import POLICIES
from report_video import text_svg


LABELS = ('A · 仅高分', 'B · 降阈值', 'C · 二阶段')
COLORS = ('#376584', '#996446', '#25806a')
AMBER = '#ba620e'


def plot(evaluation, destination):
    data = [evaluation['scores'][key]['COMBINED_SEQ'] for key in POLICIES]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), layout='constrained', width_ratios=(2.0, 1.0, 1.6))
    labels = ('IDF1', 'HOTA', 'DetA', 'AssA')
    x = np.arange(len(labels))
    for index, (values, name, color) in enumerate(zip(data, LABELS, COLORS, strict=True)):
        axes[0].bar(x + (index - 1) * .24, [100 * values[key] for key in labels], .22, color=color, label=name)
        axes[1].bar(index, values['IDSW'], color=color)
        axes[2].bar(np.array([0, 1]) + (index - 1) * .24, [values['FP'], values['FN']], .22, color=color)
    axes[0].set(xticks=x, xticklabels=labels, ylabel='分数（0–100）', title='身份、检测与关联')
    axes[0].legend(loc='upper center', fontsize=8)
    axes[0].set_ylim(0, 42)
    axes[1].set(xticks=range(3), xticklabels=('A', 'B', 'C'), title='身份切换次数')
    axes[2].set(xticks=[0, 1], xticklabels=['误检', '漏检'], title='CLEAR 计数')
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.18)
    fig.suptitle('MOT17 · 五段固定序列 · 共用候选框')
    save_chart(fig, destination)
    plt.close(fig)


def crop(case, width, height):
    boxes = [box for row in case['frames'] for box in row['gt'].values()]
    left, right = min(b[0] for b in boxes), max(b[0] + b[2] for b in boxes)
    top, bottom = min(b[1] for b in boxes), max(b[1] + b[3] for b in boxes)
    scale = min(width / max(1, right - left), height / max(1, bottom - top)) * .76
    return left - (width / scale - (right - left)) / 2, top - (height / scale - (bottom - top)) / 2, scale


def rect(box, viewport, color, *, dash='', opacity=1):
    left, top, scale = viewport
    x, y, w, h = box
    return (f'<rect x="{(x-left)*scale:.2f}" y="{(y-top)*scale:.2f}" '
            f'width="{w*scale:.2f}" height="{h*scale:.2f}" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-dasharray="{dash}" opacity="{opacity}"/>')


def panel(row, policy, ids, viewport, panel_width, panel_height, x):
    pieces = [f'<svg x="{x}" y="113" width="{panel_width}" height="{panel_height}" overflow="hidden">']
    entries = row['predictions'][policy]
    for index, gt_id in enumerate(ids):
        key = str(gt_id)
        ground = row['gt'].get(key)
        if ground is None:
            continue
        pieces.append(rect(ground, viewport, '#7a8594', dash='2 3', opacity=.7))
        item = entries[key]
        candidate = row['low_candidates'].get(key)
        if item:
            color = AMBER if item['band'] == 'low' else COLORS[index * 2]
            pieces.append(rect(item['bbox'], viewport, color, dash='5 3' if item['band'] == 'low' else ''))
            left, top, scale = viewport
            bx, by = item['bbox'][:2]
            pieces.append(text_svg(max(5, (bx-left)*scale), max(13, (by-top)*scale-4),
                                   f'ID {item["track_id"]}', size=12, color=color, weight='750'))
        elif candidate:
            pieces.append(rect(candidate['bbox'], viewport, AMBER, dash='5 3', opacity=.55))
    pieces.append('</svg>')
    for index, gt_id in enumerate(ids):
        key = str(gt_id)
        item = entries[key]
        if item:
            iou = '—' if item['association_iou'] is None else f'{item["association_iou"]:.2f}'
            stage = {"single":"单轮","low":"低分","high":"高分","birth":"建轨"}[item["stage"]]
            label = f'GT {gt_id} · ID {item["track_id"]} · s={item["score"]:.2f} · IoU {iou} · {stage}'
        elif key in row['low_candidates']:
            label = f'GT {gt_id} · 未关联 · 候选分数={row["low_candidates"][key]["score"]:.2f}'
        else:
            label = f'GT {gt_id} · 未关联'
        pieces.append(text_svg(x + 7, 113 + panel_height + 20 + index * 17, label, 11.5))
    return ''.join(pieces)


def demo(evidence, destination, floor):
    clips = [('分数下降后保持身份', evidence['continued_through_low_score']),
             ('低分框错接其他行人', evidence['low_score_cross_person_link'])]
    if any(case is None for _, case in clips):
        raise ValueError('Both measured cases are needed for the comparison')
    clip_seconds = 7
    duration = len(clips) * clip_seconds
    panel_width, panel_height = 350, 204
    width, height = 1098, 380
    keyframes = []
    for i, (_, case) in enumerate(clips):
        end = 100 * clip_seconds / duration / len(case['frames'])
        keyframes.append(f'.clip{i} {{ animation: clip{i} {duration}s steps(1,end) infinite; }} '
                         f'@keyframes clip{i} {{ 0% {{ opacity:1; }} {end:.9f}%,100% {{ opacity:0; }} }}')
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
             'font-family="system-ui,sans-serif"><title>低分框何时有用，何时会错接？</title>'
             '<desc>同一 MOT17 实测案例的三种关联策略。'
             '橙色虚线为低分框，灰色点线为标注。不含视频画面。</desc>',
             '<style>' + ' '.join(keyframes) +
             ' @media (prefers-reduced-motion: reduce) { .frame { animation: none; } }</style>',
             f'<rect width="{width}" height="{height}" fill="#f1f5f7"/>',
             text_svg(14, 28, '低分框何时有用，何时会错接？', 22, weight='750'),
             text_svg(14, 51, f'高分 ≥ 0.32 · 低分 [{floor:.2f}, 0.32) · 橙色虚线为低分框 · 灰色点线为标注',
                      13, '#4a5e6b')]
    for column, label in enumerate(LABELS):
        x = 14 + column * 360
        parts.append(text_svg(x, 105, label, 16, COLORS[column], '750'))
        parts.append(f'<rect x="{x}" y="113" width="{panel_width}" height="{panel_height+38}" '
                     'rx="4" fill="white" stroke="#d3dfe5"/>')
    for scene, (title, case) in enumerate(clips):
        viewport = crop(case, panel_width, panel_height)
        clip = case['frames']
        for index, row in enumerate(clip):
            delay = scene * clip_seconds + index * clip_seconds / len(clip)
            marker = ' · 事件帧' if row['frame'] == case['anchor_frame'] else ''
            parts.extend([f'<g class="frame clip{scene}" opacity="{int(scene == index == 0)}" '
                          f'style="animation-delay:{delay:.9f}s">',
                          text_svg(14, 76, f'{title} · {case["sequence"]} · 帧 {row["frame"]}{marker}',
                                   13, weight='700')])
            parts.extend(panel(row, policy, case['annotation_ids'], viewport,
                               panel_width, panel_height, 14 + col * 360) for col, policy in enumerate(POLICIES))
            parts.append('</g>')
    parts.extend([text_svg(14, 371, '来源为 MOTChallenge，按实测几何位置裁切并慢放。', 11),
                  '</svg>'])
    destination.write_text('\n'.join(parts) + '\n', encoding='utf-8', newline='\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/low-score'))
    args = parser.parse_args()
    evaluation = json.loads((args.results / 'evaluation.json').read_bytes())
    evidence = json.loads((args.results / 'cases.json').read_bytes())
    plot(evaluation, args.results / 'comparison.svg')
    demo(evidence, args.results / 'demo.svg', evaluation['inputs']['low_threshold'])


if __name__ == '__main__':
    main()
