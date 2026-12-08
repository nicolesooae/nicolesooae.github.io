"""
Plotting helpers for SYDE 572 Assignment 5. These only draw: value_iteration.py and q_learning.py compute the numbers.
"""

import numpy as np
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2f5bd3", "#d9602b", "#2a9d6f", "#8a4fbf", "#8a877f"
SERIES = [BLUE, ORANGE, GREEN, PURPLE, GREY]
POINT = "#1c1b19"
MUTED = "#8a877f"


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.edgecolor": "#c9c6bd",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#ebe9e3",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "legend.fontsize": 10,
    })


def _save(fig, fname):
    fig.tight_layout()
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- Problem 1 ----------
def plot_gamma_curves(runs, labels, max_change, fname):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for r, label, color in zip(runs, labels, SERIES):
        ch = max_change(r)
        ax.plot(range(1, len(ch) + 1), ch, color=color, lw=2, marker="o" if len(ch) < 40 else None, ms=4,
                label=f"{label} ({r['n']} iterations)")
    ax.axhline(1e-4, color=POINT, lw=1, ls="--")
    ax.text(60, 1.4e-4, "δ = 10⁻⁴", fontsize=9, color=POINT)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel("iteration $k$ (log scale)")
    ax.set_ylabel(r"$\max_s |V_k(s) - V_{k-1}(s)|$")
    ax.set_title("How fast VI settles for each discount factor")
    ax.set_ylim(1e-6, 3)
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, fname)


def plot_delta(changes, deltas, fname):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    k = np.arange(1, len(changes) + 1)
    keep = np.array(changes) > 1e-12
    ax.plot(k[keep], np.array(changes)[keep], color=BLUE, lw=2, marker="o", ms=4,
            label="largest change in a sweep (γ = 0.95)")
    for d, color in zip(deltas, [GREY, GREEN, PURPLE, ORANGE, POINT]):
        stop = next((i + 1 for i, c in enumerate(changes) if c <= d), None)
        ax.axhline(d, color=color, lw=0.9, ls="--")
        ax.text(k[keep][-1] + 0.3, d * 1.25, f"δ = {d:g}: stops at k = {stop}", va="bottom", fontsize=9, color=color)
    ax.set_yscale("log")
    ax.set_xlim(0.5, k[keep][-1] + 7)
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\max_s |V_k(s) - V_{k-1}(s)|$")
    ax.set_title("The stopping threshold δ against the per-sweep change")
    ax.legend(loc="lower left")
    _save(fig, fname)


def plot_trapped(hist, fname):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    k = np.arange(1, len(hist) + 1)
    ax.plot(k, -2 * (1 - 0.95 ** k), color=MUTED, lw=6, alpha=0.35, label=r"closed form $-2\,(1 - 0.95^k)$")
    ax.plot(k, hist, color=ORANGE, lw=1.8, label="$V_k$(start) from simple_rl")
    ax.axhline(-2, color=POINT, lw=1, ls="--")
    ax.text(k[-1] * 0.6, -1.93, "fixed point $V^* = -0.1/(1-0.95) = -2$", fontsize=9.5, color=POINT)
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel("value of the start state")
    ax.set_title("Boxed-in start: the Bellman backup is a geometric series")
    ax.legend(loc="upper right")
    _save(fig, fname)


def plot_sizes(rows, fname):
    S = np.array([r[1] for r in rows], float)
    total = np.array([r[2] for r in rows])
    sample = np.array([r[4] for r in rows])
    sweep = np.array([r[5] / r[6] for r in rows])
    iters = np.array([r[3] for r in rows])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    ax.loglog(S, total, color=BLUE, lw=2, marker="o", label="total time printed by the demo")
    ax.loglog(S, sample, color=ORANGE, lw=1.6, marker="s", ls="--", label="estimating $T$ (1000 samples per $(s,a)$)")
    ax.loglog(S, sweep, color=GREEN, lw=1.6, marker="^", ls="--", label="one sweep of Bellman backups")
    ref = total[0] * S / S[0]
    ax.loglog(S, ref, color=MUTED, lw=1, ls=":", label=r"$\propto |S|$ (reference)")
    ax.set_xlabel("number of states $|S|$ (log)")
    ax.set_ylabel("seconds (log)")
    ax.set_title("Run time against state count")
    ax.legend(fontsize=9)
    for s, n in zip(S, [r[0] for r in rows]):
        ax.annotate(f"{n}×{n}", (s, total[list(S).index(s)]), xytext=(-8, 8), textcoords="offset points",
                    fontsize=8.5, color=MUTED)
    ax2.plot(S, iters, color=PURPLE, lw=2, marker="o")
    ax2.set_ylim(0, max(iters) * 1.2)
    ax2.set_xlabel("number of states $|S|$")
    ax2.set_ylabel("iterations to reach δ = 10⁻⁴")
    ax2.set_title("Iterations needed")
    _save(fig, fname)


# ---------- Problem 2 ----------
def _band(ax, R, color, label, lw=2, ls="-"):
    """Mean over instances of the cumulative reward, with the library's band: 1.96 * sd / sqrt(instances)."""
    C = np.cumsum(R, axis=1)
    m, h = C.mean(axis=0), 1.96 * C.std(axis=0) / np.sqrt(len(C))
    ep = np.arange(1, C.shape[1] + 1)
    ax.fill_between(ep, m - h, m + h, color=color, alpha=0.15, lw=0)
    ax.plot(ep, m, color=color, lw=lw, ls=ls, label=label)


def plot_cumulative(curves, random_R, best, title, fname, per_episode=True):
    if not per_episode:                 # one panel only, sized to stay legible at half the page width
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for (label, R), color in zip(curves.items(), SERIES):
            _band(ax, R, color, label, lw=3.5)
        _band(ax, random_R, GREY, "Random agent", lw=1.8, ls="--")
        ax.set_xlabel("episode")
        ax.set_ylabel("cumulative reward (mean of 5 runs)")
        ax.set_title(title)
        ax.legend(loc="lower left")
        _save(fig, fname)
        return
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for (label, R), color in zip(curves.items(), SERIES):
        _band(ax, R, color, label)
        ax2.plot(np.arange(1, R.shape[1] + 1), R.mean(axis=0), color=color, lw=1.6, label=label)
    _band(ax, random_R, GREY, "Random agent", lw=1.6, ls="--")
    ax2.plot(np.arange(1, random_R.shape[1] + 1), random_R.mean(axis=0), color=GREY, lw=1.4, ls="--",
             label="Random agent")
    if best is not None:
        ax2.axhline(best, color=POINT, lw=1, ls=":")
        ax2.text(1, best + 0.6, f"best possible ({best:.1f})", fontsize=9, color=POINT)
    ax.set_xlabel("episode")
    ax.set_ylabel("cumulative reward (mean of 5 runs)")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=9.5)
    ax2.set_xlabel("episode")
    ax2.set_ylabel("reward in that episode (mean of 5 runs)")
    ax2.set_title("Reward per episode")
    ax2.set_ylim(-21.5, 3)
    _save(fig, fname)


def plot_schedule(fname):
    """simple_rl's annealing: x_t = x_0 / (1 + (t / 1000) * (episode + 1) / 2000), applied to epsilon and alpha."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for steps_per_ep, color, label in [(200, BLUE, "every episode times out (200 steps)"),
                                       (40, GREEN, "every episode reaches the goal in 40 steps")]:
        ep = np.arange(0, 501)
        t = ep * steps_per_ep
        ax.plot(ep, 1 / (1 + (t / 1000) * (ep + 1) / 2000), color=color, lw=2, label=label)
    ax.axvline(60, color=POINT, lw=1, ls="--")
    ax.text(66, 0.08, "60 episodes\n(the -m agent run)", fontsize=9, color=POINT)
    ax.set_xlabel("episode")
    ax.set_ylabel(r"$\varepsilon_t / \varepsilon_0 = \alpha_t / \alpha_0$")
    ax.set_ylim(0, 1.05)
    ax.set_title("simple_rl's annealing schedule")
    ax.legend(loc="upper right", fontsize=9.5)
    _save(fig, fname)


def plot_boxed_q(hist, actions, fname):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ep = np.arange(1, len(hist) + 1)
    for j, (a, color) in enumerate(zip(actions, SERIES)):
        ax.plot(ep, hist[:, j], color=color, lw=1.8, label=f"Q(start, {a})")
    ax.axhline(-2, color=POINT, lw=1, ls="--")
    ax.text(ep[-1] * 0.55, -1.9, r"$-0.1 / (1 - \gamma) = -2$", fontsize=9.5, color=POINT)
    ax.set_xlabel("episode (200 steps each)")
    ax.set_ylabel("learned Q-value at the start")
    ax.set_title("Boxed in: Q-learning learns the value of being stuck")
    ax.legend(loc="upper right", fontsize=9.5)
    _save(fig, fname)
