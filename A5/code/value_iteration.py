"""
SYDE 572 Assignment 5, Problem 1: value iteration with simple_rl's value_iteration_update_viz_example.

Each run does exactly what the demo's main() does: generate_MDP(...) -> ValueIteration(mdp, max_iterations, delta)
-> run_vi_histories(), timed the same way, then mdp.visualize_policy_values(...) on the last history (the demo's
--skip frame), saved to PNG. The equivalent command line is printed for every run.

V(start) is always read from the last recorded sweep, v_hist[-1]. The second number run_vi_histories() returns is
not that: it is one extra Bellman backup of the start state computed after the loop, so it is one update ahead
(e.g. -0.195 instead of the start's value after the single sweep at delta = 1).

    (a)   4x4 gridworld: start (1,1), wall (1,2), goal (4,4), lava (4,3)
    (b)   gamma in {0.9, 0.7, 0.1, 0.001} and gamma = 1, delta fixed at 1e-4
    (c)   delta in {1, 0.1, 0.01, 0.001, 0.0001}, gamma fixed at 0.95
    (d)   start boxed in by walls (1,2), (2,1), (2,2); goal (4,4); no lava
    (e)   default gridworld at 5x5 ... 25x25: time, iterations, and the cost split

    python value_iteration.py      (prints every number in the report and saves the figures to ../media/)
"""

import os
import time

import numpy as np

import common
from common import MEDIA, capture_window, seed
from simple_rl.planning.ValueIterationClass import ValueIteration

DEMO = common.load_demo("value_iteration_update_viz_example")
DEFAULTS = dict(width=4, height=3, init_loc=(1, 1), goal_locs=[(3, 3)], lava_locs=[(3, 2)], gamma=0.95,
                walls=[(2, 2)], slip_prob=0.05, delta=0.0001, max_iter=500)
GRID_ABC = dict(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[(4, 3)], walls=[(1, 2)])
GRID_D = dict(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[], walls=[(1, 2), (2, 1), (2, 2)])
ARROW = {"up": "^", "down": "v", "left": "<", "right": ">"}
MOVE = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}


def command(p):
    """The demo command line that reproduces a run."""
    return (f"python value_iteration_update_viz_example.py -w {p['width']} -H {p['height']} -s {p['slip_prob']} "
            f"-g {p['gamma']} -il '{p['init_loc']}' -gl '{p['goal_locs']}' -ll '{p['lava_locs']}' "
            f"-W '{p['walls']}' -d {p['delta']} -m {p['max_iter']} --skip")


def run(s=0, screenshot=None, **kw):
    """One run of the demo. Returns the MDP, the planner, the histories and the demo's timing."""
    p = {**DEFAULTS, **kw}
    seed(s)
    mdp = DEMO.generate_MDP(p["width"], p["height"], p["init_loc"], p["goal_locs"], p["lava_locs"], p["gamma"],
                            p["walls"], p["slip_prob"])
    st = time.time()
    vi = ValueIteration(mdp, max_iterations=p["max_iter"], delta=p["delta"])
    n, _one_backup_ahead, q_hist, v_hist = vi.run_vi_histories()
    took = time.time() - st
    v0 = next(v for s_, v in v_hist[-1].items() if (s_.x, s_.y) == p["init_loc"])
    if screenshot:
        with capture_window(os.path.join(MEDIA, screenshot)):
            mdp.visualize_policy_values(lambda s_: q_hist[-1][s_], lambda s_: v_hist[-1][s_])
    return dict(p=p, mdp=mdp, vi=vi, n=n, v0=v0, q_hist=q_hist, v_hist=v_hist, took=took)


def state_at(r, x, y):
    return next(s for s in r["vi"].get_states() if (s.x, s.y) == (x, y))


def greedy_path(r, limit=30):
    """Follow the final greedy policy from the start with no slips, as the arrows on the screen do."""
    mdp, pol = r["mdp"], r["q_hist"][-1]
    pos, path = r["p"]["init_loc"], [r["p"]["init_loc"]]
    for _ in range(limit):
        if pos in r["p"]["goal_locs"] or pos in r["p"]["lava_locs"]:
            break
        a = pol[state_at(r, *pos)]
        nx, ny = pos[0] + MOVE[a][0], pos[1] + MOVE[a][1]
        if 1 <= nx <= mdp.width and 1 <= ny <= mdp.height and (nx, ny) not in r["p"]["walls"]:
            pos = (nx, ny)
        path.append(pos)
        if path.count(pos) > 2:
            return path, "loops"
    return path, ("goal" if pos in r["p"]["goal_locs"] else "lava" if pos in r["p"]["lava_locs"] else "no goal")


def q_gap(r, x, y):
    """Best minus second-best Q at a state: how decisively the arrow is chosen."""
    s = state_at(r, x, y)
    q = sorted((r["vi"].get_q_value(s, a) for a in r["mdp"].get_actions()), reverse=True)
    return q[0] - q[1]


def max_change(r):
    """max_s |V_k(s) - V_{k-1}(s)| after every sweep, the quantity VI compares with delta."""
    prev, out = {}, []
    for v in r["v_hist"]:
        out.append(max(abs(v[s] - prev.get(s, 0.0)) for s in v))
        prev = v
    return out


def policy_grid(r):
    mdp, pol = r["mdp"], r["q_hist"][-1]
    rows = []
    for y in range(mdp.height, 0, -1):
        row = ""
        for x in range(1, mdp.width + 1):
            if (x, y) in r["p"]["walls"]:
                row += " #"
            elif (x, y) in r["p"]["goal_locs"]:
                row += " G"
            elif (x, y) in r["p"]["lava_locs"]:
                row += " L"
            else:
                row += " " + ARROW[pol[state_at(r, x, y)]]
        rows.append(row)
    return rows


def arrow_stability(kw, seeds=range(10)):
    """Number of non-terminal states whose arrow changes when only the sampled transition model is re-drawn."""
    pols = [run(s, **kw) for s in seeds]
    states = [(s.x, s.y) for s in pols[0]["vi"].get_states() if not s.is_terminal()]
    return sum(len({r["q_hist"][-1][state_at(r, *xy)] for r in pols}) > 1 for xy in states), len(states)


if __name__ == "__main__":
    import plots

    plots.setup_style()
    np.set_printoptions(precision=4, suppress=True)

    # ----- (a) -----
    a = run(screenshot="p1a_grid.png", **GRID_ABC)
    print("(a) 4x4 gridworld\n    " + command(a["p"]))
    print(f"    {a['n']} iterations, V(start) = {a['v0']:.4f}")
    print("\n".join("      " + row for row in policy_grid(a)))

    # ----- (b) discount factor -----
    print("\n(b) discount factor, delta = 1e-4")
    print(f"  action order {a['mdp'].get_actions()}: in each sweep the arrow is the first action whose Q is strictly "
          f"larger than the ones before it, so an exact tie would always be drawn as the first action, up")
    rows_b = []
    for g in [0.95, 0.9, 0.7, 0.1, 0.001, 1.0]:
        r = run(screenshot=f"p1b_gamma_{g}.png", gamma=g, **GRID_ABC)
        path, end = greedy_path(r)
        changed, total = arrow_stability({**GRID_ABC, "gamma": g})
        gap = q_gap(r, 1, 1)
        rows_b.append((g, r["n"], r["v0"], len(path) - 1, end, gap, changed, total))
        print(f"  gamma = {g}:  {r['n']} iterations,  V(start) = {r['v0']:.5f},  greedy path {end} in {len(path) - 1} "
              f"steps {path},  best - second-best Q at the start {gap:.2e},  "
              f"arrows that change with the sampled model {changed}/{total}")
        print("\n".join("      " + row for row in policy_grid(r)))
        vals = r["v_hist"][-1]
        print("      V: " + "  ".join(f"{(s.x, s.y)} {vals[s]:+.4f}" for s in sorted(vals, key=lambda s: (-s.y, s.x))))
        # The demo draws the arrow chosen during the last in-place sweep; run on until nothing changes at all
        full = run(gamma=g, delta=1e-15, max_iter=5000, screenshot=f"p1b_gamma_{g}_full.png" if g < 0.5 else None,
                   **GRID_ABC)
        fpath, fend = greedy_path(full)
        s0 = state_at(full, 1, 1)
        q0 = {a_: full["vi"].get_q_value(s0, a_) for a_ in full["mdp"].get_actions()}
        top = max(q0.values())
        print(f"      run to delta = 1e-15 ({full['n']} iterations): greedy path {fend} in {len(fpath) - 1} steps;  "
              f"arrow at the start {full['q_hist'][-1][s0]};  Q(start): "
              + ", ".join(f"{a_} {q:.12f} (best {q - top:+.1e})" for a_, q in q0.items()))
        print("\n".join("      " + row for row in policy_grid(full)))
    # gamma = 1 on a gridworld with no way to a terminal state
    stuck = run(gamma=1.0, **GRID_D)
    print(f"  gamma = 1 with the start boxed in (grid of part d): {stuck['n']} iterations (cap 500), "
          f"V(start) = {stuck['v_hist'][-1][state_at(stuck, 1, 1)]:.4f}, last change {max_change(stuck)[-1]:.4f}")
    plots.plot_gamma_curves([run(gamma=g, **GRID_ABC) for g in [0.95, 0.7, 0.1, 1.0]] + [stuck],
                            ["γ = 0.95", "γ = 0.7", "γ = 0.1", "γ = 1", "γ = 1, start boxed in"],
                            max_change, os.path.join(MEDIA, "p1b_convergence.png"))

    # ----- (c) delta -----
    print("\n(c) delta, gamma = 0.95")
    ref = run(delta=1e-12, max_iter=10000, **GRID_ABC)
    ref_v = {(s.x, s.y): v for s, v in ref["v_hist"][-1].items()}
    rows_c = []
    for d in [1, 0.1, 0.01, 0.001, 0.0001]:
        r = run(delta=d, **GRID_ABC)
        err = max(abs(v - ref_v[(s.x, s.y)]) for s, v in r["v_hist"][-1].items())
        same = sum(r["q_hist"][-1][s] == ref["q_hist"][-1][state_at(ref, s.x, s.y)]
                   for s in r["vi"].get_states() if not s.is_terminal())
        rows_c.append((d, r["n"], r["v0"], err, same))
        print(f"  delta = {d:<7}  {r['n']:2d} iterations,  V(start) = {r['v0']:.5f},  max |V - V*| = {err:.2e},  "
              f"arrows equal to the converged policy: {same}/13")
    ch = max_change(ref)
    print("    max change per sweep: " + ", ".join(f"{c:.2e}" for c in ch[:12]))
    print("    ratio of successive changes: " + ", ".join(f"{b / a_:.3f}" for a_, b in zip(ch[1:10], ch[2:11])))
    plots.plot_delta(ch, [d for d, *_ in rows_c], os.path.join(MEDIA, "p1c_delta.png"))

    # ----- (d) agent boxed in -----
    d = run(screenshot="p1d_grid.png", **GRID_D)
    print("\n(d) start boxed in by walls\n    " + command(d["p"]))
    s0 = state_at(d, 1, 1)
    print(f"    {d['n']} iterations,  V(start) = {d['v_hist'][-1][s0]:.6f}   (fixed point -0.1 / (1 - 0.95) = -2)")
    print("    transitions from the start: " + ", ".join(
        f"{a_}: {dict((str(k), round(v, 3)) for k, v in d['vi'].trans_dict[s0][a_].items())}"
        for a_ in d["mdp"].get_actions()))
    hist = [v[s0] for v in d["v_hist"]]
    closed = [-2 * (1 - 0.95 ** k) for k in range(1, len(hist) + 1)]
    print("    V_k(start), k = 1..5:  " + ", ".join(f"{v:.5f}" for v in hist[:5])
          + "   closed form -2(1 - 0.95^k): " + ", ".join(f"{v:.5f}" for v in closed[:5]))
    print(f"    max |V_k(start) - closed form| over all k = {max(abs(a_ - b) for a_, b in zip(hist, closed)):.2e}")
    vals = d["v_hist"][-1]
    print("    V at every state: " + "  ".join(f"{(s.x, s.y)} {vals[s]:+.4f}" for s in sorted(vals, key=lambda s: (-s.y, s.x))))
    print(f"    reward for entering the goal = {d['mdp'].reward_func(s0, 'up', state_at(d, 4, 4)):.2f}")
    plots.plot_trapped(hist, os.path.join(MEDIA, "p1d_value.png"))

    # ----- (e) grid size -----
    print("\n(e) grid size (all other parameters default), median of 5 runs")
    rows_e = []
    for n in [5, 10, 15, 20, 25]:
        # The same five runs, timed in two parts: the demo's timer covers ValueIteration(...) + run_vi_histories();
        # run_vi_histories() first builds the sampled model (cached afterwards), then sweeps.
        samp, sweeps, totals, iters = [], [], [], []
        for s in range(5):
            seed(s)
            mdp = DEMO.generate_MDP(n, n, (1, 1), [(3, 3)], [(3, 2)], 0.95, [(2, 2)], 0.05)
            t0 = time.time()
            vi = ValueIteration(mdp, max_iterations=500, delta=0.0001)
            vi._compute_matrix_from_trans_func()
            t1 = time.time()
            k, *_ = vi.run_vi_histories()
            t2 = time.time()
            samp.append(t1 - t0)
            sweeps.append(t2 - t1)
            totals.append(t2 - t0)
            iters.append(k)
        S = len(vi.get_states())
        succ = max(len(vi.trans_dict[s][a_]) for s in vi.get_states() for a_ in mdp.get_actions())
        i = sorted(range(5), key=lambda j: totals[j])[2]          # the run with the median total time
        k = iters[i]
        med_it = sorted(iters)[2]
        rows_e.append((n, S, totals[i], med_it, samp[i], sweeps[i], k, succ))
        print(f"  {n:2d}x{n:<2d}  |S| = {S:3d}   time {totals[i]:.3f} s   iterations {med_it} (median; runs: {iters})   "
              f"building the model {samp[i]:.3f} s ({100 * samp[i] / totals[i]:.0f}% of the time),  sweeps "
              f"{sweeps[i]:.3f} s = {1000 * sweeps[i] / k:.2f} ms/sweep over that run's {k} sweeps,  max successors per (s,a) {succ}   "
              f"(all from the run with the median total of 5; totals {', '.join(f'{t:.3f}' for t in totals)})")
    S = np.array([r[1] for r in rows_e], float)
    for name, col in [("total time", 2), ("sampling", 4), ("one sweep", None), ("all sweeps", 5), ("iterations", 3)]:
        y = np.array([r[5] / r[6] if col is None else r[col] for r in rows_e])
        print(f"    log-log slope of {name} vs |S|: {np.polyfit(np.log(S), np.log(y), 1)[0]:.2f}")
    plots.plot_sizes(rows_e, os.path.join(MEDIA, "p1e_time.png"))
    big = run(width=25, height=25, screenshot="p1e_25x25.png")
    print(f"  25x25 screenshot: {big['n']} iterations")
