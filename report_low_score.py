"""Draw a fixed-evaluation score figure and an animated comparison of two measured cases."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate_low_score import POLICIES
from report_video import text_svg


LABELS = ('A · high only', 'B · lower threshold', 'C · two stages')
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
    axes[0].set(xticks=x, xticklabels=labels, ylabel='Score (0–100)', title='Identity, detection and association')
    axes[0].legend(loc='upper center', fontsize=8)
    axes[0].set_ylim(0, 42)
    axes[1].set(xticks=range(3), xticklabels=('A', 'B', 'C'), title='ID switches')
    axes[2].set(xticks=[0, 1], xticklabels=['False positives', 'False negatives'], title='CLEAR counts')
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.18)
    fig.suptitle('MOT17 · five fixed sequences · identical candidate boxes')
    fig.savefig(destination, metadata={'Date': None})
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
            label = f'GT {gt_id} · ID {item["track_id"]} · s={item["score"]:.2f} · IoU {iou} · {item["stage"]}'
        elif key in row['low_candidates']:
            label = f'GT {gt_id} · no linked ID · candidate s={row["low_candidates"][key]["score"]:.2f}'
        else:
            label = f'GT {gt_id} · no linked ID'
        pieces.append(text_svg(x + 7, 113 + panel_height + 20 + index * 17, label, 11.5))
    return ''.join(pieces)


def demo(evidence, destination, floor):
    clips = [('Continuity through a score drop', evidence['continued_through_low_score']),
             ('A low box links to the wrong person', evidence['low_score_cross_person_link'])]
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
             'font-family="system-ui,sans-serif"><title>When low-score boxes help and hurt</title>'
             '<desc>Three tracker policies applied to the same measured MOT17 cases. '
             'Amber dashed boxes have low scores. Dotted gray boxes are annotations. No video pixels are used.</desc>',
             '<style>' + ' '.join(keyframes) +
             ' @media (prefers-reduced-motion: reduce) { .frame { animation: none; } }</style>',
             f'<rect width="{width}" height="{height}" fill="#f1f5f7"/>',
             text_svg(14, 28, 'When low-score boxes help and hurt', 22, weight='750'),
             text_svg(14, 51, f'High ≥ 0.32 · low [{floor:.2f}, 0.32) · orange dashes: low score · gray dots: annotation',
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
            marker = ' · event frame' if row['frame'] == case['anchor_frame'] else ''
            parts.extend([f'<g class="frame clip{scene}" opacity="{int(scene == index == 0)}" '
                          f'style="animation-delay:{delay:.9f}s">',
                          text_svg(14, 76, f'{title} · {case["sequence"]} · frame {row["frame"]}{marker}',
                                   13, weight='700')])
            parts.extend(panel(row, policy, case['annotation_ids'], viewport,
                               panel_width, panel_height, 14 + col * 360) for col, policy in enumerate(POLICIES))
            parts.append('</g>')
    parts.extend([text_svg(14, 371, 'Source: MOTChallenge. Measured geometry, cropped and slowed for viewing.', 11),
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
