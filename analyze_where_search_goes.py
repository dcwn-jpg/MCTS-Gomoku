"""
analyze_where_search_goes.py - shows WHERE the search spends its simulations for different priors.

For each position and prior it runs MCTS with the same seeds, then reports:
  * mean column  (visit-weighted; columns a..i = 1..9, the middle of the board is 5.0)
  * mean row     (rows 1..9, the middle is 5.0)
  * share of visits in the left / middle / right third of the board
  * share of visits on the three most-visited moves (how concentrated the search is)
and draws heat maps. Sweeps then vary the spread (sigma), the exploration constant
and the simulation budget for the centre prior.

Outputs (prefix set by --out):
  <out>_prior_shapes.png, <out>_visit_heatmaps.png, <out>.csv, <out>_tables.txt
"""
from __future__ import print_function
import argparse
import csv
import sys
import time

import numpy as np

import priors as P

SIZE = P.SIZE


def share_stats(visits, size=SIZE):
    total = float(visits.sum())
    share = visits / total
    idx = np.arange(size * size)
    cols, rows = idx % size, idx // size
    third = cols * 3 // size
    return {
        'mean_col': float((share * cols).sum() + 1),
        'mean_row': float((share * rows).sum() + 1),
        'left': 100 * float(share[third == 0].sum()),
        'middle': 100 * float(share[third == 1].sum()),
        'right': 100 * float(share[third == 2].sum()),
        'top3': 100 * float(np.sort(share)[-3:].sum()),
    }


def mean_sd(values):
    values = np.array(values, dtype=float)
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    return values.mean(), sd


class Report(object):
    def __init__(self):
        self.lines = []

    def out(self, text=''):
        print(text)
        sys.stdout.flush()
        self.lines.append(text)

    def save(self, path):
        with open(path, 'w') as f:
            f.write('\n'.join(self.lines) + '\n')


def draw_panel(ax, plt, grid, moves, title, vmax, annotate_min=2.0):
    ax.imshow(grid, cmap='YlOrRd', vmin=0, vmax=vmax)
    taken = set(moves)
    for i, m in enumerate(moves):
        r, c = divmod(m, SIZE)
        ax.add_patch(plt.Circle((c, r), 0.34, facecolor='black' if i % 2 == 0 else 'white',
                                edgecolor='black', linewidth=1.2))
    for r in range(SIZE):
        for c in range(SIZE):
            if r * SIZE + c not in taken and grid[r, c] >= annotate_min:
                ax.text(c, r, '{:.0f}'.format(grid[r, c]), ha='center', va='center', fontsize=7)
    ax.set_xticks(range(SIZE))
    ax.set_xticklabels(list('abcdefghi')[:SIZE], fontsize=7)
    ax.set_yticks(range(SIZE))
    ax.set_yticklabels([str(i + 1) for i in range(SIZE)], fontsize=7)
    ax.set_title(title, fontsize=9)


def plot_prior_shapes(plt, names, kw, path):
    """ heat maps of the prior probability of each move on the empty board """
    state0, _ = P.build_position([])
    grids = [P.prior_vector(n, state0, **kw).reshape(SIZE, SIZE) * 100 for n in names]
    vmax = max(g.max() for g in grids)
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 4.4), squeeze=False)
    for ax, name, g in zip(axes[0], names, grids):
        mc = float((g.sum(axis=0) / 100 * np.arange(1, SIZE + 1)).sum())
        draw_panel(ax, plt, g, [], '{} prior\nmean column {:.2f}'.format(name, mc), vmax, annotate_min=1.5)
    fig.suptitle('Prior probability of each move on the empty board (%)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Where does the search go? Heat maps and mean-column numbers.')
    ap.add_argument('--priors', nargs='+', default=['uniform', 'left', 'center', 'right'])
    ap.add_argument('--positions', nargs='+', default=['empty', 'quiet_midgame', 'left_cluster'])
    ap.add_argument('--sims', type=int, default=400, help='simulations per move')
    ap.add_argument('--seeds', type=int, default=3, help='number of seeds (0..n-1)')
    ap.add_argument('--sigma', type=float, default=2.0, help='spread of the Option A priors, in cells')
    ap.add_argument('--eps', type=float, default=0.1, help='share of the prior kept uniform')
    ap.add_argument('--shift', type=float, default=2.0, help='columns the left/right priors are moved from the middle')
    ap.add_argument('--c-puct', type=float, default=5.0)
    ap.add_argument('--no-sweeps', action='store_true')
    ap.add_argument('--out', default='where_search_goes')
    args = ap.parse_args()

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        print('matplotlib not installed: tables and CSV will be written, but no figures '
              '(install with: pip install matplotlib)')

    rep = Report()
    seeds = list(range(args.seeds))
    kw = dict(sigma=args.sigma, eps=args.eps, shift=args.shift)
    rep.out('Settings: {} simulations per move, seeds {}, sigma {}, eps {}, shift {}, c_puct {}'.format(
        args.sims, seeds, args.sigma, args.eps, args.shift, args.c_puct))

    # ---- 1. the priors themselves on the empty board --------------------------------
    if plt is not None:
        plot_prior_shapes(plt, args.priors, kw, args.out + '_prior_shapes.png')

    # ---- 2. main experiment ---------------------------------------------------------
    csv_file = open(args.out + '.csv', 'w')
    writer = csv.writer(csv_file)
    writer.writerow(['position', 'prior', 'seed', 'mean_col', 'mean_row', 'left_pct', 'middle_pct', 'right_pct',
                     'top3_pct', 'chosen_move', 'seconds'])
    avg_grids = {}
    for pos_name in args.positions:
        pos = P.POSITIONS[pos_name]
        state, board = P.build_position(pos['moves'])
        rep.out('')
        rep.out('=' * 78)
        rep.out('Position: {} - {}'.format(pos_name, pos['text']))
        rep.out('{:<10s} {:>14s} {:>12s} {:>7s} {:>8s} {:>7s} {:>9s}   {}'.format(
            'prior', 'mean col', 'mean row', 'left %', 'middle %', 'right %', 'top-3 %', 'chosen move per seed'))
        for prior in args.priors:
            per_seed, grid_sum, chosen = [], np.zeros(SIZE * SIZE), []
            for s in seeds:
                action, visits, secs = P.run_search(state, board, prior, args.sims, s, c_puct=args.c_puct, **kw)
                st = share_stats(visits)
                per_seed.append(st)
                grid_sum += visits / visits.sum()
                chosen.append(P.cell_name(action))
                writer.writerow([pos_name, prior, s, round(st['mean_col'], 3), round(st['mean_row'], 3),
                                 round(st['left'], 1), round(st['middle'], 1), round(st['right'], 1),
                                 round(st['top3'], 1), P.cell_name(action), round(secs, 1)])
            csv_file.flush()
            avg_grids[(pos_name, prior)] = grid_sum / len(seeds) * 100
            mc, mc_sd = mean_sd([x['mean_col'] for x in per_seed])
            mr, mr_sd = mean_sd([x['mean_row'] for x in per_seed])
            rep.out('{:<10s} {:>7.2f} +-{:4.2f} {:>6.2f} +-{:4.2f} {:>7.1f} {:>8.1f} {:>7.1f} {:>9.1f}   {}'.format(
                prior, mc, mc_sd, mr, mr_sd,
                np.mean([x['left'] for x in per_seed]), np.mean([x['middle'] for x in per_seed]),
                np.mean([x['right'] for x in per_seed]), np.mean([x['top3'] for x in per_seed]),
                ' '.join(chosen)))
    csv_file.close()

    if plt is not None:
        fig, axes = plt.subplots(len(args.positions), len(args.priors),
                                 figsize=(3.4 * len(args.priors), 3.5 * len(args.positions)), squeeze=False)
        for i, pos_name in enumerate(args.positions):
            vmax = max(avg_grids[(pos_name, n)].max() for n in args.priors)
            for j, name in enumerate(args.priors):
                g = avg_grids[(pos_name, name)].reshape(SIZE, SIZE)
                mc = float((g.sum(axis=0) / 100 * np.arange(1, SIZE + 1)).sum())
                draw_panel(axes[i][j], plt, g, P.POSITIONS[pos_name]['moves'],
                           '{} | {}\nmean column {:.2f}'.format(pos_name, name, mc), vmax)
        fig.suptitle('Share of root visits per move (%), average over {} seeds, {} simulations'.format(
            len(seeds), args.sims), fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(args.out + '_visit_heatmaps.png', dpi=140)
        plt.close(fig)

    # ---- 3. sweeps on the empty board, centre prior -----------------------------------
    if not args.no_sweeps:
        state, board = P.build_position([])

        def measure(sims, c_puct, sigma, prior='center'):
            stats = []
            for s in seeds:
                _, v, _ = P.run_search(state, board, prior, sims, s, c_puct=c_puct,
                                       sigma=sigma, eps=args.eps, shift=args.shift)
                stats.append(share_stats(v))
            mc, sd = mean_sd([x['mean_col'] for x in stats])
            return mc, sd, np.mean([x['middle'] for x in stats]), np.mean([x['top3'] for x in stats])

        rep.out('')
        rep.out('=' * 78)
        rep.out('Sweeps on the empty board (centre prior unless stated). Middle of the board = column 5.0')
        rep.out('{:<26s} {:>14s} {:>10s} {:>9s}'.format('setting', 'mean col', 'middle %', 'top-3 %'))
        mc, sd, mid, top = measure(args.sims, args.c_puct, args.sigma, prior='uniform')
        rep.out('{:<26s} {:>7.2f} +-{:4.2f} {:>10.1f} {:>9.1f}'.format('uniform (reference)', mc, sd, mid, top))
        for sigma in (1.0, 2.0, 4.0):
            mc, sd, mid, top = measure(args.sims, args.c_puct, sigma)
            rep.out('{:<26s} {:>7.2f} +-{:4.2f} {:>10.1f} {:>9.1f}'.format('sigma = {}'.format(sigma), mc, sd, mid, top))
        for c in (1.0, 2.0, 5.0, 10.0):
            mc, sd, mid, top = measure(args.sims, c, args.sigma)
            rep.out('{:<26s} {:>7.2f} +-{:4.2f} {:>10.1f} {:>9.1f}'.format('c_puct = {}'.format(c), mc, sd, mid, top))
        for sims in (100, 400, 800):
            mc, sd, mid, top = measure(sims, args.c_puct, args.sigma)
            rep.out('{:<26s} {:>7.2f} +-{:4.2f} {:>10.1f} {:>9.1f}'.format('simulations = {}'.format(sims), mc, sd, mid, top))

    rep.save(args.out + '_tables.txt')
    rep.out('')
    rep.out('Saved: {0}.csv, {0}_tables.txt{1}'.format(
        args.out, ', {0}_prior_shapes.png, {0}_visit_heatmaps.png'.format(args.out) if plt is not None else ''))


if __name__ == '__main__':
    main()
