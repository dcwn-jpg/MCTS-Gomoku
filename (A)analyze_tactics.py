"""
analyze_tactics.py - tables and an efficiency chart for the tactical test positions.

For each position (a forced block that white must find) and each prior, it runs MCTS at several
simulation budgets with the same seeds, and records
  * whether the chosen move was a good reply
  * the share of root visits spent on the good replies
  * seconds per search
The efficiency chart plots visit share on the good reply against simulations per move:
a prior that helps reaches a high share with fewer simulations.

Outputs (prefix set by --out):
  <out>.csv, <out>_tables.txt, <out>_efficiency_chart.png
"""
from __future__ import print_function
import argparse
import csv
import sys

import numpy as np

import priors as P

COLOURS = {'uniform': '#7f7f7f', 'center': '#1f77b4', 'left': '#2ca02c', 'right': '#9467bd', 'threat': '#d62728'}


def main():
    ap = argparse.ArgumentParser(description='Tactical tables and efficiency chart.')
    ap.add_argument('--priors', nargs='+', default=['uniform', 'center', 'threat'])
    ap.add_argument('--positions', nargs='+', default=['closed_four', 'open_three'])
    ap.add_argument('--sims-list', nargs='+', type=int, default=[50, 100, 200, 400, 800])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--eps', type=float, default=0.1)
    ap.add_argument('--c-puct', type=float, default=5.0)
    ap.add_argument('--out', default='tactics')
    ap.add_argument('--from-csv', action='store_true',
                    help='skip the searches: rebuild tables and chart from an existing <out>.csv')
    args = ap.parse_args()

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import ScalarFormatter, NullFormatter
    except ImportError:
        plt = None
        print('matplotlib not installed: tables and CSV will be written, but no chart '
              '(install with: pip install matplotlib)')

    seeds = list(range(args.seeds))
    lines = []

    def out(text=''):
        print(text)
        sys.stdout.flush()
        lines.append(text)

    out('Settings: simulations {}, seeds {}, c_puct {}, sigma {}, eps {}'.format(
        args.sims_list, seeds, args.c_puct, args.sigma, args.eps))

    results = {}      # (position, prior, sims) -> list of (ok, share, seconds)
    if args.from_csv:
        with open(args.out + '.csv') as fh:
            for row in csv.DictReader(fh):
                key = (row['position'], row['prior'], int(row['sims']))
                results.setdefault(key, []).append(
                    (row['good_reply_chosen'] == '1', float(row['good_visit_share_pct']), float(row['seconds'])))
    else:
        f = open(args.out + '.csv', 'w')
        writer = csv.writer(f)
        writer.writerow(['position', 'prior', 'sims', 'seed', 'chosen_move', 'good_reply_chosen', 'good_visit_share_pct', 'seconds'])
        for pos_name in args.positions:
            pos = P.POSITIONS[pos_name]
            good = pos['good']
            state, board = P.build_position(pos['moves'])
            for prior in args.priors:
                for sims in args.sims_list:
                    runs = []
                    for s in seeds:
                        action, visits, secs = P.run_search(state, board, prior, sims, s, c_puct=args.c_puct,
                                                            sigma=args.sigma, eps=args.eps)
                        ok = action in good
                        share = 100.0 * visits[good].sum() / visits.sum()
                        runs.append((ok, share, secs))
                        writer.writerow([pos_name, prior, sims, s, P.cell_name(action), int(ok), round(share, 1), round(secs, 1)])
                    f.flush()
                    results[(pos_name, prior, sims)] = runs
                    print('  done: {} / {} / {} simulations'.format(pos_name, prior, sims))
                    sys.stdout.flush()
        f.close()

    n_seeds = len(next(iter(results.values())))

    # ---- tables ----------------------------------------------------------------------
    for pos_name in args.positions:
        pos = P.POSITIONS[pos_name]
        out('')
        out('=' * 78)
        out('{} - {}'.format(pos_name, pos['text']))
        out('good replies: {}'.format(', '.join(P.cell_name(a) for a in pos['good'])))
        out('each cell: good move chosen (out of {} seeds) | mean % of root visits on good replies'.format(n_seeds))
        out('{:>6s} '.format('sims') + ' '.join('{:>18s}'.format(p) for p in args.priors))
        for sims in args.sims_list:
            cells = []
            for prior in args.priors:
                runs = results[(pos_name, prior, sims)]
                cells.append('{:>2d}/{} | {:>6.1f}%    '.format(sum(r[0] for r in runs), len(runs), np.mean([r[1] for r in runs])))
            out('{:>6d} '.format(sims) + ' '.join('{:>18s}'.format(c) for c in cells))

    out('')
    out('=' * 78)
    out('Mean seconds per search at {} simulations (this machine; compare the priors, not the absolute numbers)'.format(
        args.sims_list[-1]))
    for prior in args.priors:
        secs = [r[2] for pos_name in args.positions for r in results[(pos_name, prior, args.sims_list[-1])]]
        out('  {:<9s} {:6.1f}s'.format(prior, np.mean(secs)))

    with open(args.out + '_tables.txt', 'w') as tf:
        tf.write('\n'.join(lines) + '\n')

    # ---- efficiency chart ---------------------------------------------------------------
    if plt is not None:
        fig, axes = plt.subplots(1, len(args.positions), figsize=(6.0 * len(args.positions), 4.6), squeeze=False)
        for ax, pos_name in zip(axes[0], args.positions):
            for prior in args.priors:
                shares = [[r[1] for r in results[(pos_name, prior, s)]] for s in args.sims_list]
                mean = [np.mean(x) for x in shares]
                ax.plot(args.sims_list, mean, marker='o', label=prior, color=COLOURS.get(prior))
                ax.fill_between(args.sims_list, [min(x) for x in shares], [max(x) for x in shares],
                                alpha=0.15, color=COLOURS.get(prior))
            ax.set_xscale('log')
            ax.set_xticks(args.sims_list)
            ax.get_xaxis().set_major_formatter(ScalarFormatter())
            ax.get_xaxis().set_minor_formatter(NullFormatter())
            ax.set_ylim(-2, 102)
            ax.set_xlabel('simulations per move')
            ax.set_ylabel('% of root visits on a good reply')
            ax.set_title('{}\n(good: {})'.format(pos_name, ', '.join(P.cell_name(a) for a in P.POSITIONS[pos_name]['good'])), fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(title='prior', loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=len(args.priors), frameon=False)
        fig.suptitle('Search efficiency on forced-block positions (line = mean over {} seeds, band = min to max)'.format(n_seeds), fontsize=11)
        fig.tight_layout()
        fig.savefig(args.out + '_efficiency_chart.png', dpi=150)
        plt.close(fig)
        out('')
        out('Saved: {0}.csv, {0}_tables.txt, {0}_efficiency_chart.png'.format(args.out))


if __name__ == '__main__':
    main()
