"""Plot per-sequence tracking scores with the range across dropout seeds."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/generalization'))
    args = parser.parse_args()
    report = json.loads((args.results / 'metrics.json').read_text(encoding='utf-8'))
    levels = sorted({trial['dropout'] for trial in report['trials']})
    sequences = report['protocol']['evaluation_sequences']
    fig, axes = plt.subplots(2, len(sequences), figsize=(10.8, 5.4), sharex=True, layout='constrained')
    for col, sequence in enumerate(sequences):
        axes[0, col].set_title(sequence.removesuffix('-FRCNN'))
        for row, metric in enumerate(('IDF1', 'IDSW')):
            axis = axes[row, col]
            for label, variant, color in (('Last observed box', 'last_box', '#3c6785'),
                                          ('Kalman prediction', 'kalman', '#a04536')):
                samples = [np.asarray([trial['scores'][variant][sequence][metric] for trial in report['trials']
                                       if trial['dropout'] == level]) * (100 if metric == 'IDF1' else 1)
                           for level in levels]
                x = np.asarray(levels) * 100
                axis.plot(x, [values.mean() for values in samples], marker='o', label=label, color=color)
                axis.fill_between(x, [values.min() for values in samples], [values.max() for values in samples],
                                  color=color, alpha=0.17)
            axis.grid(alpha=0.2)
            axis.set_ylabel('IDF1 points' if metric == 'IDF1' else 'ID switches')
            axis.set_xticks(np.asarray(levels) * 100)
            if row == 1:
                axis.set_xlabel('Detection dropout probability (%)')
    axes[0, 0].legend(fontsize=8)
    fig.savefig(args.results / 'dropout.svg', metadata={'Date': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
