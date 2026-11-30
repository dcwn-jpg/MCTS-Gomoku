from __future__ import print_function
import sys
import io
import time
import contextlib
import numpy as np
from gomoku_env import GomokuEnv
import mcts_puct as mp

SIZE = 9
N_SIMUL = 800
SEEDS = [0, 1, 2]


def rc(row, col):
    return row * SIZE + col


def build_position(moves):
    """ replay moves (black first) in the real environment; returns state, board """
    env = GomokuEnv(SIZE, 2, display=False)
    state, board = env.reset()
    for m in moves:
        state, board, _, _ = env.step(m)
    return state, board


def search(state, board, mode, n_simul, seed):
    """ run one MCTS search; returns chosen action and root visit counts """
    np.random.seed(seed)
    agent = mp.MCTS(SIZE, 2, n_simul, prior_mode=mode)
    with contextlib.redirect_stdout(io.StringIO()):
        action = agent.get_action(state, board)
    visits = agent.tree[hash(state.tobytes())][:, 0].copy()
    return action, visits


def stones_text(moves, show=None):
    """ ascii board; X = black, O = white, * = cells in `show` """
    grid = [['.'] * SIZE for _ in range(SIZE)]
    for i, m in enumerate(moves):
        grid[m // SIZE][m % SIZE] = 'X' if i % 2 == 0 else 'O'
    for m in (show or []):
        if grid[m // SIZE][m % SIZE] == '.':
            grid[m // SIZE][m % SIZE] = '*'
    cols = '   ' + ' '.join('abcdefghi'[:SIZE])
    lines = [cols]
    for r in range(SIZE):
        lines.append('{:2} '.format(r + 1) + ' '.join(grid[r]))
    return '\n'.join(lines)


def grid_text(values, fmt):
    lines = []
    for r in range(SIZE):
        lines.append(' '.join(fmt.format(values[r * SIZE + c]) for c in range(SIZE)))
    return '\n'.join(lines)


def name(a):
    return '{}{}'.format('abcdefghi'[a % SIZE], a // SIZE + 1)


def uniform_prior(state):
    rows = state.reshape(-1, SIZE ** 2)
    empty = 1 - (rows[0] + rows[1])
    return empty / empty.sum()


def threat_prior(state):
    windows, incidence = mp.build_windows(SIZE)
    rows = state.reshape(-1, SIZE ** 2)
    empty = 1 - (rows[0] + rows[1])
    return mp.threat_prior(state, empty, windows, incidence)


SCENARIOS = [
    # (title, moves, correct moves for the player to move or None, explanation)
    ('Empty board', [], None,
     'Black to move. Nothing to attack or defend yet.'),
    ('Closed four: white must block',
     [rc(4, 3), rc(4, 2), rc(4, 4), rc(1, 6), rc(4, 5), rc(7, 3), rc(4, 6)],
     [rc(4, 7)],
     'White to move. Black has four in a row on row 5 (d5-g5) with a white stone on c5; only h5 completes five, so h5 is forced.'),
    ('Open three: white should block an end',
     [rc(4, 3), rc(1, 1), rc(4, 4), rc(7, 7), rc(4, 5)],
     [rc(4, 2), rc(4, 6)],
     'White to move. Black has an open three on row 5 (d5-f5). If white ignores it, black makes an open four and wins. Good blocks: c5 or g5.'),
]


def main(which=None):
    summary = []
    for idx, (title, moves, correct, text) in enumerate(SCENARIOS):
        if which is not None and idx not in which:
            continue
        state, board = build_position(moves)
        print('=' * 72)
        print(title)
        print(text)
        print(stones_text(moves, correct))
        if correct:
            print('(* marks the good reply: {})'.format(', '.join(name(a) for a in correct)))
        print()
        print('Prior used by the search at the root (percent):')
        print('  uniform:\n' + grid_text(uniform_prior(state) * 100, '{:5.1f}'))
        print('  threat:\n' + grid_text(threat_prior(state) * 100, '{:5.1f}'))

        for mode in ('uniform', 'threat'):
            t0 = time.time()
            action, visits = search(state, board, mode, N_SIMUL, SEEDS[0])
            print('\nRoot visit counts after {} simulations, {} prior, seed {} ({:.0f}s):'.format(
                N_SIMUL, mode, SEEDS[0], time.time() - t0))
            print(grid_text(visits, '{:4.0f}'))
            print('chosen move:', name(action))
        sys.stdout.flush()

        if correct:
            print('\nRepeat over seeds {} ({} simulations each):'.format(SEEDS, N_SIMUL))
            for mode in ('uniform', 'threat'):
                picked, share = [], []
                for seed in SEEDS:
                    action, visits = search(state, board, mode, N_SIMUL, seed)
                    picked.append(action in correct)
                    share.append(visits[correct].sum() / visits.sum() * 100)
                print('  {:8s}: chose a good reply in {}/{} runs; visits on good replies per run: {}'.format(
                    mode, sum(picked), len(picked), ', '.join('{:.0f}%'.format(s) for s in share)))
                summary.append((title, mode, sum(picked), len(picked), np.mean(share)))
            sys.stdout.flush()

    print('=' * 72)
    print('SUMMARY (share of root visits spent on the good replies)')
    for title, mode, ok, n, share in summary:
        print('  {:42s} {:8s} good move chosen {}/{}   mean visit share {:.0f}%'.format(title, mode, ok, n, share))


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]] or None)
