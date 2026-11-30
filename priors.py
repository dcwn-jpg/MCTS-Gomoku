"""
priors.py - prior library and a PUCT subclass for the prior experiments.

The ORIGINAL mcts_puct.py and gomoku_env.py are imported and left unedited.
PriorMCTS is a subclass of the original MCTS class. It replaces one method
(_get_pucb, where the prior lives) and wraps another (_selection, so that the
exploration constant can be changed without editing the hard-coded 5).

Priors available through make_prior(name, ...):
    'uniform'  the original behaviour (1 / number of legal moves)
    'center'   Option A, Gaussian around the middle of the board
    'left'     Option A, Gaussian shifted `shift` columns to the left
    'right'    Option A, Gaussian shifted `shift` columns to the right
    'threat'   Option C, scores cells by the lines they would make or block

Every prior is a function prior(state, empty) -> vector of 81 probabilities
that is 0 on occupied cells and sums to 1.
"""
from __future__ import print_function
import contextlib
import io
import time

import numpy as np
from numpy import sqrt

from gomoku_env import GomokuEnv
import mcts_puct as orig

N, Q, COLOR, WHITE = orig.N, orig.Q, orig.COLOR, orig.WHITE
SIZE = orig.BOARD_SIZE
HISTORY = orig.HISTORY

WIN_LEN = 5
THREAT_WEIGHTS = (1.0, 4.0, 20.0, 150.0, 5000.0)   # window value by stones already in it (0..4)


# ---------------------------------------------------------------------------
# Option A: position-based (centre / left / right) priors
# ---------------------------------------------------------------------------
def make_center_prior(size, col, row, sigma, eps):
    """ Gaussian bump centred on (row, col). sigma is the spread in cells.
    eps is the share of probability kept uniform so no legal move is starved. """
    rr, cc = np.divmod(np.arange(size * size), size)
    weight = np.exp(-((rr - row) ** 2 + (cc - col) ** 2) / (2.0 * sigma ** 2))

    def prior(state, empty):
        w = weight * empty
        return (1 - eps) * w / w.sum() + eps * empty / empty.sum()
    return prior


# ---------------------------------------------------------------------------
# Option C: threat-based prior
# ---------------------------------------------------------------------------
def build_windows(size, n=WIN_LEN):
    """ every run of n cells (rows, columns, both diagonals) and a window-by-cell 0/1 table """
    windows = []
    for r in range(size):
        for c in range(size):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r, end_c = r + dr * (n - 1), c + dc * (n - 1)
                if 0 <= end_r < size and 0 <= end_c < size:
                    windows.append([(r + dr * i) * size + (c + dc * i) for i in range(n)])
    windows = np.array(windows)
    incidence = np.zeros((len(windows), size * size))
    for w, cells in enumerate(windows):
        incidence[w, cells] = 1.0
    return windows, incidence


def make_threat_prior(size, weights=THREAT_WEIGHTS, defence_weight=0.9, alpha=1.0, eps=0.1):
    """ scores every empty cell by the five-cell windows it belongs to, for the player to move:
    windows it could still complete (attack) and windows the opponent could still complete (defence) """
    windows, incidence = build_windows(size)
    weights = np.array(weights, dtype=float)

    def prior(state, empty):
        rows = state.reshape(-1, size * size)
        theirs, mine = rows[0], rows[1]          # last mover / player to move
        my_n = np.minimum(mine[windows].sum(axis=1).astype(int), 4)
        their_n = np.minimum(theirs[windows].sum(axis=1).astype(int), 4)
        attack = np.where(their_n == 0, weights[my_n], 0.0)
        defend = np.where(my_n == 0, weights[their_n], 0.0)
        score = (attack + defence_weight * defend) @ incidence
        w = (score * empty) ** alpha
        return (1 - eps) * w / w.sum() + eps * empty / empty.sum()
    return prior


def make_prior(name, size=SIZE, sigma=2.0, eps=0.1, shift=2.0, row=None, col=None, **threat_kw):
    """ build a prior by name; returns None for 'uniform' (meaning: use the original scalar prior) """
    name = name.lower()
    if name == 'uniform':
        return None
    if name == 'threat':
        return make_threat_prior(size, eps=eps, **threat_kw)
    mid = (size - 1) / 2.0
    if name in ('center', 'middle'):
        col0 = mid
    elif name == 'left':
        col0 = mid - shift
    elif name == 'right':
        col0 = mid + shift
    else:
        raise ValueError("unknown prior '{}'".format(name))
    if col is not None:
        col0 = col
    return make_center_prior(size, col0, mid if row is None else row, sigma, eps)


# ---------------------------------------------------------------------------
# The agent: original MCTS + a replaceable prior
# ---------------------------------------------------------------------------
class PriorMCTS(orig.MCTS):
    def __init__(self, board_size, n_history, n_simul, prior='uniform', c_puct=5, **prior_kw):
        super(PriorMCTS, self).__init__(board_size, n_history, n_simul)
        if prior is None or isinstance(prior, str):
            self.prior_name = 'uniform' if prior is None else prior
            self.prior_fn = make_prior(self.prior_name, board_size, **prior_kw)
        else:                                   # a ready-made prior function
            self.prior_name = 'custom'
            self.prior_fn = prior
        self.c_puct = c_puct                    # must be > 0 (0 is the original's "final decision" switch)

    def _selection(self, key, c_pucb):
        # the original passes a hard-coded 5 during simulations and 0 for the final move
        if c_pucb != 0:
            c_pucb = self.c_puct
        return super(PriorMCTS, self)._selection(key, c_pucb)

    def _get_pucb(self, edges, c_pucb):
        legal_move, no_legal_loc = self._get_legal_move(self.board)
        if self.prior_fn is None or c_pucb == 0:
            # uniform = original; at the final root decision the score is unused (and self.state is stale)
            prior = 1 / len(legal_move)
        else:
            prior = self.prior_fn(self.state, 1.0 - no_legal_loc)
        total_N = edges.sum(0)[N]
        if self.board[COLOR][0] == WHITE:       # black's turn
            no_legal_loc *= -9999
            return edges[:, Q] + c_pucb * prior * sqrt(total_N) / (edges[:, N] + 1) + no_legal_loc
        no_legal_loc *= 9999                    # white's turn
        return edges[:, Q] - c_pucb * prior * sqrt(total_N) / (edges[:, N] + 1) + no_legal_loc


# ---------------------------------------------------------------------------
# Test positions and helpers shared by the analysis scripts
# ---------------------------------------------------------------------------
def rc(row, col):
    return row * SIZE + col


def cell_name(action, size=SIZE):
    return '{}{}'.format('abcdefghi'[action % size], action // size + 1)


# moves are played black first; 'good' lists the best replies for the player to move
POSITIONS = {
    'empty': dict(
        moves=[], good=None,
        text='Empty board, black to move'),
    'quiet_midgame': dict(
        moves=[rc(4, 4), rc(3, 3), rc(4, 5), rc(5, 5)], good=None,
        text='Four stones in the middle, no tactics, black to move'),
    'left_cluster': dict(
        moves=[rc(4, 1), rc(3, 2), rc(5, 1), rc(5, 2)], good=None,
        text='Four stones on the left side, no tactics, black to move'),
    'closed_four': dict(
        moves=[rc(4, 3), rc(4, 2), rc(4, 4), rc(1, 6), rc(4, 5), rc(7, 3), rc(4, 6)], good=[rc(4, 7)],
        text='Black has a closed four on row 5; white must block at h5'),
    'open_three': dict(
        moves=[rc(4, 3), rc(1, 1), rc(4, 4), rc(7, 7), rc(4, 5)], good=[rc(4, 2), rc(4, 6)],
        text='Black has an open three on row 5; white should block at c5 or g5'),
}


def build_position(moves):
    """ replay moves (black first) in the real environment; returns state, board """
    env = GomokuEnv(SIZE, HISTORY, display=False)
    state, board = env.reset()
    for m in moves:
        state, board, _, done = env.step(m)
        assert not done, 'position is already finished'
    return state, board


def run_search(state, board, prior, sims, seed, c_puct=5, **prior_kw):
    """ one MCTS search; returns (chosen action, root visit counts, seconds) """
    np.random.seed(seed)
    agent = PriorMCTS(SIZE, HISTORY, sims, prior=prior, c_puct=c_puct, **prior_kw)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        action = agent.get_action(state, board)
    secs = time.time() - t0
    visits = agent.tree[hash(state.tobytes())][:, N].copy()
    return int(action), visits, secs


def prior_vector(name, state, size=SIZE, **prior_kw):
    """ the prior a given name produces at a position, as a vector of 81 probabilities """
    fn = make_prior(name, size, **prior_kw)
    rows = state.reshape(-1, size * size)
    empty = 1.0 - (rows[0] + rows[1])
    if fn is None:
        return empty / empty.sum()
    return fn(state, empty)
