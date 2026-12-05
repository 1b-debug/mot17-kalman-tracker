"""Make a score figure and a short playback of measured track geometry."""

from argparse import ArgumentParser
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from observations import read_cache, scale_box
from perception import associate_frames


MODELS = {'scratch': 'COCO scratch detector', 'official': 'Ultralytics pretrained detector'}
PALETTE = ('#286c96', '#984732', '#27806e', '#875d27', '#584f94', '#9c4875')


def plot_comparison(report, destination):
    fig, (metrics, switches) = plt.subplots(1, 2, figsize=(11, 4.0), width_ratios=(3, 1), layout='constrained')
    keys = ('IDF1', 'HOTA', 'DetA', 'AssA')
    group = np.arange(len(keys))
    for i, (name, variant) in enumerate((('scratch', 'last_box'), ('scratch', 'kalman'),
                                          ('official', 'last_box'), ('official', 'kalman'))):
        scores = report['evaluation'][name]['scores'][variant]['COMBINED_SEQ']
        label = f'{name} / {variant.replace("_", " ")}'
        color = ['#376584', '#8bb0c4', '#a24d36', '#da9a78'][i]
        metrics.bar(group + (i - 1.5) * .18, [100 * scores[key] for key in keys], width=.17, color=color, label=label)
        switches.bar(i, scores['IDSW'], color=color)
    metrics.set(xticks=group, xticklabels=keys, ylabel='Score (0–100)', title='Detection and identity scores')
    metrics.legend(ncols=2, fontsize=8)
    switches.set(xticks=[0.5, 2.5], xticklabels=['scratch', 'official'], ylabel='Count', title='ID switches')
    for axis in (metrics, switches):
        axis.grid(axis='y', alpha=.18)
        axis.set_axisbelow(True)
    fig.savefig(destination, metadata={'Date': None})
    plt.close(fig)


def text_svg(x, y, text, size=14, color='#243642', weight='400'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(text))}</text>'


def track_geometry(history, raster, panel):
    pieces = []
    highest = sorted(history, key=lambda value: (-value['score'], value['track_id']))[:24]
    for item in highest:
        x, y, width, height = scale_box(item['bbox'], raster, panel)
        track = item['track_id']
        ink = PALETTE[track % len(PALETTE)]
        pieces.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
                      f'fill="none" stroke="{ink}" stroke-width="1.6"/>')
        pieces.append(text_svg(round(x, 1), max(10, round(y - 3, 1)), track, size=9, color=ink, weight='700'))
    return ''.join(pieces)


def animate_frame(index, count, seconds):
    fraction = index / count
    next_fraction = (index + 1) / count
    if not index:
        values, times = 'visible;hidden;hidden', f'0;{next_fraction:.6f};1'
    else:
        values = 'hidden;visible;visible' if index == count - 1 else 'hidden;visible;hidden;hidden'
        times = f'0;{fraction:.6f};1' if index == count - 1 else f'0;{fraction:.6f};{next_fraction:.6f};1'
    return (f'<animate attributeName="visibility" calcMode="discrete" values="{values}" keyTimes="{times}" '
            f'dur="{seconds:.4f}s" repeatCount="indefinite"/>')


def write_demo(report, directory):
    sequence = report['cases']['wrong_association']['sequence']
    center = report['cases']['wrong_association']['after']['frame']
    tracks = {}
    for name in MODELS:
        path = directory / 'cache' / name / sequence / 'detections.jsonl'
        header, detections, _ = read_cache(path)
        tracks[name], _ = associate_frames(detections, True, report['thresholds'][name], report['association_iou'],
                                          report['protocol']['max_age_frames'])
    raster = header['reference_size']
    stride = max(1, round(header['fps'] / 8))
    n_frames = 29
    offset = max(0, min(center - 1 - n_frames * stride // 2, len(detections) - n_frames * stride))
    selected = range(offset, min(len(detections), offset + n_frames * stride), stride)
    duration = len(selected) * stride / header['fps']
    panel = (460, round(460 * raster[1] / raster[0]))
    width, height = 982, panel[1] + 158
    layout = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
              'font-family="system-ui,sans-serif"><title>Offline pedestrian perception playback</title>'
              '<desc>Real detection and trajectory boxes in annotation coordinates, without the source video pixels.</desc>',
              f'<rect width="{width}" height="{height}" fill="#f2f6f8"/>',
              text_svg(20, 33, 'Offline pedestrian perception', 23, weight='700'),
              text_svg(20, 56, f'{sequence} · 640 input · Kalman association in both panels', 13, '#4a5e6b')]
    for col, label in enumerate(MODELS.values()):
        x = 20 + col * 482
        layout.extend([text_svg(x, 82, label, 15, weight='700'),
                       f'<rect x="{x}" y="94" width="{panel[0]}" height="{panel[1]}" fill="#fff" stroke="#ced9e0"/>'])
    for offset, frame in enumerate(selected):
        visible = 'visible' if offset == 0 else 'hidden'
        layout.extend([f'<g visibility="{visible}">', animate_frame(offset, len(selected), duration),
                       text_svg(20, panel[1] + 116, f'Frame {frame + 1} · up to 24 observations per panel', 13)])
        for col, name in enumerate(MODELS):
            layout.append(f'<g transform="translate({20 + col * 482} 94)">' +
                          track_geometry(tracks[name][frame], raster, panel) + '</g>')
        layout.append('</g>')
    layout.extend([text_svg(20, panel[1] + 140, 'Source sequence: MOTChallenge. Only detector boxes and track IDs are shown.', 11),
                   '</svg>'])
    (directory / 'demo.svg').write_text('\n'.join(layout) + '\n', encoding='utf-8', newline='\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/video-perception'))
    args = parser.parse_args()
    raw = json.loads((args.results / 'metrics.json').read_bytes())
    plot_comparison(raw, args.results / 'comparison.svg')
    write_demo(raw, args.results)


if __name__ == '__main__':
    main()
