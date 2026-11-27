"""
head_to_head.py - two MCTS agents with different priors play each other, colours swapped.

Uses the ORIGINAL mcts_puct.py through the PriorMCTS subclass in priors.py.
Prior names: uniform, center, left, right, threat.

Examples:
    python head_to_head.py --games 20 --sims 200
    python head_to_head.py --games 20 --sims 200 --prior-a center --prior-b uniform
    python head_to_head.py --games 20 --sims 200 --prior-a center --prior-b left --opening 2
"""
from __future__ import print_function
import argparse
import csv
import math
import sys
import time

import numpy as np

import priors as P
from gomoku_env import GomokuEnv

SIZE = P.SIZE
HISTORY = P.HISTORY


def quiet_action(agent, state, board):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return agent.get_action(state, board)


def play_game(black_agent, white_agent, seed, opening_plies):
    """ returns (reward, number_of_moves); reward +1 black win, -1 white win, 0 draw """
    np.random.seed(seed)
    env = GomokuEnv(SIZE, HISTORY, display=False)
    state, board = env.reset()
    done, z, idx = False, 0, 0
    while not done:
        if idx < opening_plies:
            fill = board[P.orig.CURRENT] + board[P.orig.OPPONENT]
            action = int(np.random.choice(np.argwhere(fill != 1).flatten()))
        else:
            agent = black_agent if idx % 2 == 0 else white_agent
            action = quiet_action(agent, state, board)
        state, board, z, done = env.step(action)
        idx += 1
    black_agent.reset_tree()
    white_agent.reset_tree()
    return z, idx


def wilson(score, n, z=1.96):
    """ approximate 95% interval for a proportion (score = wins + 0.5 * draws) """
    if n == 0:
        return 0.0, 0.0
    p = score / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def main():
    ap = argparse.ArgumentParser(description='Head-to-head: prior A against prior B, colours swapped.')
    ap.add_argument('--games', type=int, default=10, help='number of games (use an even number)')
    ap.add_argument('--sims', type=int, default=200, help='simulations per move for BOTH agents')
    ap.add_argument('--prior-a', default='threat')
    ap.add_argument('--prior-b', default='uniform')
    ap.add_argument('--sigma', type=float, default=2.0, help='spread of the centre/left/right priors')
    ap.add_argument('--eps', type=float, default=0.1, help='share of the prior kept uniform')
    ap.add_argument('--c-puct', type=float, default=5.0, help='exploration constant for BOTH agents')
    ap.add_argument('--seed', type=int, default=0, help='first game seed (game g uses seed + g)')
    ap.add_argument('--opening', type=int, default=0, help='random opening plies, to make games differ more')
    ap.add_argument('--csv', default='h2h_results.csv')
    args = ap.parse_args()

    kw = dict(sigma=args.sigma, eps=args.eps, c_puct=args.c_puct)
    agent_a = P.PriorMCTS(SIZE, HISTORY, args.sims, prior=args.prior_a, **kw)
    agent_b = P.PriorMCTS(SIZE, HISTORY, args.sims, prior=args.prior_b, **kw)
    name_a, name_b = 'A ({})'.format(args.prior_a), 'B ({})'.format(args.prior_b)
    print('Head-to-head: {} vs {} | {} games | {} simulations per move | c_puct = {} | opening plies = {}'.format(
        name_a, name_b, args.games, args.sims, args.c_puct, args.opening))

    wins = {'A': 0, 'B': 0, 'draw': 0}
    by_colour = {'A_black': [0, 0, 0], 'A_white': [0, 0, 0]}      # [A wins, B wins, draws]
    t_start = time.time()
    with open(args.csv, 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['game', 'seed', 'black', 'white', 'result', 'moves', 'seconds'])
        for g in range(args.games):
            a_is_black = (g % 2 == 0)
            black, white = (agent_a, agent_b) if a_is_black else (agent_b, agent_a)
            t0 = time.time()
            z, moves = play_game(black, white, args.seed + g, args.opening)
            secs = time.time() - t0
            if z == 0:
                result, col_idx = 'draw', 2
            elif (z == 1) == a_is_black:
                result, col_idx = 'A', 0
            else:
                result, col_idx = 'B', 1
            wins[result] += 1
            by_colour['A_black' if a_is_black else 'A_white'][col_idx] += 1
            writer.writerow([g + 1, args.seed + g, 'A' if a_is_black else 'B', 'B' if a_is_black else 'A',
                             result, moves, round(secs, 1)])
            f.flush()
            print('Game {:2d}/{}: A is {}, result: {:6s} ({} moves, {:.0f}s)'.format(
                g + 1, args.games, 'black' if a_is_black else 'white',
                {'A': 'A won', 'B': 'B won', 'draw': 'draw'}[result], moves, secs))
            sys.stdout.flush()

    n = args.games
    score_a = wins['A'] + 0.5 * wins['draw']
    low, high = wilson(score_a, n)
    print()
    print('=' * 64)
    print('Games: {}   total time: {:.0f}s'.format(n, time.time() - t_start))
    print('  {:<18s} wins: {}'.format(name_a, wins['A']))
    print('  {:<18s} wins: {}'.format(name_b, wins['B']))
    print('  draws: {}'.format(wins['draw']))
    print('Score of A (win = 1, draw = 0.5): {:.1f}/{} = {:.0f}%   approx. 95% interval {:.0f}% to {:.0f}%'.format(
        score_a, n, 100.0 * score_a / n, 100 * low, 100 * high))
    for key, label in (('A_black', 'A as black'), ('A_white', 'A as white')):
        aw, bw, dr = by_colour[key]
        print('  {:<11s}: A won {}, B won {}, draws {}'.format(label, aw, bw, dr))
    print('If the interval contains 50%, these games cannot separate the two priors.')


if __name__ == '__main__':
    main()
