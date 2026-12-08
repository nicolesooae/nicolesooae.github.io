"""
SYDE 572 Assignment 5, Problem 2: Q-learning with simple_rl's q_learning_viz_example.

experiment() does what the demo does with `-m agent`: build the gridworld with the demo's generate_MDP, make a
QLearningAgent and a RandomAgent, and call run_agents_on_mdp(..., episodes=60, steps=200, instances=5,
success_reward=1). Three things are added: a fixed random seed (so every setting sees the same random numbers),
open_plot=False, and a wrapper that records how each episode ended (goal, lava or timeout) without changing what the
library does. The per-episode rewards are read back from the CSV files the library writes, and plotted as the
library does: cumulative reward averaged over the 5 instances, with a 95% band (1.96 standard errors).

    (b) epsilon in {0.01, 0.5, 0.99}, plus 1 and 0
    (c) alpha in {0.01, 0.5, 0.99}
    (d) uniform (epsilon-greedy) vs softmax exploration
    (e) annealing on / off (cumulative reward, the schedule, and the learning visualizer: frames saved part-way
        through and at the end, and how each of its 500 episodes ended)
    (f) the start boxed in by walls

    python q_learning.py      (prints every number in the report and saves the figures to ../media/)
"""

import contextlib
import glob
import io
import os
import tempfile
from collections import deque

import numpy as np

import common
from common import MEDIA, capture_window, seed
from simple_rl.agents import QLearningAgent, RandomAgent
from simple_rl.planning import ValueIteration
from simple_rl.run_experiments import run_agents_on_mdp, run_single_agent_on_mdp

DEMO = common.load_demo("q_learning_viz_example")
DEFAULT_WALLS = [(2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2), (10, 2), (1, 3), (2, 3), (4, 3),
                 (1, 4), (2, 4), (4, 4), (5, 4), (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5), (7, 5), (9, 5),
                 (10, 5), (1, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6), (10, 6), (1, 7), (7, 7), (8, 7),
                 (9, 7), (10, 7), (4, 8), (5, 8), (7, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (9, 9),
                 (10, 9), (1, 10), (2, 10), (3, 10), (9, 10), (10, 10)]
MAZE = dict(width=10, height=10, init_loc=(1, 1), goal_locs=[(10, 8)],
            lava_locs=[(9, 1), (8, 5), (2, 5), (8, 3), (1, 8)], walls=DEFAULT_WALLS, gamma=0.95, slip_prob=0.05)
AGENT = dict(epsilon=0.1, alpha=0.2, explore="uniform", anneal=False)        # the demo's defaults
EPISODES, STEPS, INSTANCES = 60, 200, 5                                       # the demo's -m agent settings
SEED = 0


def make_mdp(**kw):
    p = {**MAZE, **kw}
    return DEMO.generate_MDP(p["width"], p["height"], p["init_loc"], p["goal_locs"], p["lava_locs"], p["gamma"],
                             p["walls"], p["slip_prob"])


def make_agent(mdp, **kw):
    p = {**AGENT, **kw}
    return QLearningAgent(mdp.get_actions(), epsilon=p["epsilon"], alpha=p["alpha"], gamma=MAZE["gamma"],
                          explore=p["explore"], anneal=p["anneal"])


SNAPSHOTS = [10, 50, 200]      # learning-visualizer frames saved after these episodes (the final frame is episode 500)


def watch_learning(mdp, agent, tag, steps=200):
    """While mdp.visualize_learning runs: record how each episode ends and its length, and save the window after the
    episodes in SNAPSHOTS. The visualizer itself is not changed; this wraps mdp.execute_agent_action (to see episode
    ends, which happen at a terminal state or after 200 steps) and pygame.display.update (to save the next frame,
    which shows the values after that episode). Returns (ends, lengths, snaps, restore), where snaps lists
    (episode, total steps so far, epsilon, alpha) at each saved frame."""
    import pygame
    ends, lengths, snaps = [], [], []
    state = {"n": 0, "save": None}
    step, update = mdp.execute_agent_action, pygame.display.update

    def tracked_step(action):
        reward, s_ = step(action)
        state["n"] += 1
        if s_.is_terminal() or state["n"] == steps:
            ends.append("timeout" if not s_.is_terminal() else
                        "goal" if (s_.x, s_.y) in mdp.goal_locs else "lava")
            lengths.append(state["n"])
            state["n"] = 0
            if len(ends) in SNAPSHOTS:
                state["save"] = os.path.join(MEDIA, f"p2e_learning_{tag}_ep{len(ends)}.png")
                snaps.append((len(ends), sum(lengths), agent.epsilon, agent.alpha))
        return reward, s_

    def tracked_update(*a):
        update(*a)
        if state["save"]:
            pygame.image.save(pygame.display.get_surface(), state["save"])
            state["save"] = None

    def restore():
        pygame.display.update = update

    mdp.execute_agent_action = tracked_step
    pygame.display.update = tracked_update
    return ends, lengths, snaps, restore


def experiment(mdp_kw=None, instances=INSTANCES, seed_=SEED, **agent_kw):
    """The demo's agent mode. Returns {"Random": R, "Q": R, "ends": {"Random": E, "Q": E}}, where R holds the reward
    of every episode (instances x episodes) and E how that episode ended: "goal", "lava" or "timeout"."""
    mdp = make_mdp(**(mdp_kw or {}))
    ql = make_agent(mdp, **agent_kw)
    rand = RandomAgent(actions=mdp.get_actions())

    # Record how each episode ends, without changing what the library does.
    events = []
    step = mdp.execute_agent_action

    def tracked_step(action):
        reward, state = step(action)
        if state.is_terminal():
            events.append("goal" if (state.x, state.y) in mdp.goal_locs else "lava")
        return reward, state

    mdp.execute_agent_action = tracked_step
    for agent, key in [(rand, "Random"), (ql, "Q")]:
        def end_of_episode(end=agent.end_of_episode, key=key):
            events.append(("end", key))
            end()
        agent.end_of_episode = end_of_episode

    seed(seed_)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        run_agents_on_mdp([rand, ql], mdp, open_plot=False, episodes=EPISODES, steps=STEPS, instances=instances,
                          success_reward=1, dir_for_plot=tmp)
        out = {}
        for f in glob.glob(os.path.join(tmp, "*", "*.csv")):
            name = os.path.basename(f)[:-4]
            rows = [line.strip().rstrip(",") for line in open(f) if line.strip()]
            out[name] = np.array([[float(v) for v in row.split(",")] for row in rows])
    out["Q"] = out.pop(str(ql))

    ends, last = {"Random": [], "Q": []}, None
    for ev in events:
        if isinstance(ev, tuple):
            ends[ev[1]].append(last or "timeout")
            last = None
        else:
            last = ev
    out["ends"] = {k: np.array(v).reshape(instances, EPISODES) for k, v in ends.items()}
    return out


def summary(R):
    """Mean cumulative reward after the last episode with its 95% band, and mean reward per episode over the last 10."""
    cum = R.sum(axis=1)
    half = 1.96 * cum.std(ddof=0) / np.sqrt(len(cum))          # the library's band (population sd)
    return cum.mean(), half, R[:, -10:].mean()


def shortest_path(mdp_kw=None):
    """Fewest moves from the start to the goal, avoiding walls and lava (breadth-first search, no slips)."""
    p = {**MAZE, **(mdp_kw or {})}
    blocked = set(p["walls"]) | set(p["lava_locs"])
    dist, todo = {p["init_loc"]: 0}, deque([p["init_loc"]])
    while todo:
        x, y = todo.popleft()
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            n = (x + dx, y + dy)
            if 1 <= n[0] <= p["width"] and 1 <= n[1] <= p["height"] and n not in blocked and n not in dist:
                dist[n] = dist[(x, y)] + 1
                todo.append(n)
    return dist.get(p["goal_locs"][0])


def report(label, out, key="Q", check=None):
    """The 5-run numbers behind the graph, and (check=agent settings) the same setting re-run 20 times, new seed."""
    def line(o, n):
        c, h, last = summary(o[key])
        E = o["ends"][key]
        rate = lambda E_, what: 100 * np.mean(E_ == what)
        return (f"{n:2d} runs: cumulative {c:7.1f} ± {h:5.1f}, last-10 mean {last:6.2f}, episodes ending at "
                f"goal/lava/timeout {rate(E, 'goal'):4.1f}/{rate(E, 'lava'):4.1f}/{rate(E, 'timeout'):4.1f}% "
                f"(last 10: {rate(E[:, -10:], 'goal'):4.1f}/{rate(E[:, -10:], 'lava'):4.1f}/"
                f"{rate(E[:, -10:], 'timeout'):4.1f}%)")
    print(f"    {label}")
    print("        " + line(out, INSTANCES))
    if check is not None:
        print("        " + line(experiment(instances=20, seed_=SEED + 1, **check), 20))


if __name__ == "__main__":
    import plots

    plots.setup_style()
    L = shortest_path()
    best = 0.9 - 0.1 * (L - 1)
    print(f"Maze: 10x10, start (1,1), goal (10,8); shortest safe path {L} moves -> best episode reward {best:.1f}")

    # the maze itself, with the VI policy (the demo's `-m policy`)
    mdp = make_mdp()
    seed(SEED)
    vi = ValueIteration(mdp)
    vi.run_vi()
    with capture_window(os.path.join(MEDIA, "p2_maze_policy.png")):
        mdp.visualize_policy_values(lambda s: vi.policy(s), lambda s: vi.value_func[s])
    print(f"    VI value of the start state: {vi.value_func[mdp.get_init_state()]:.3f}")

    base = experiment()
    print("\nDefaults (epsilon 0.1, alpha 0.2, uniform, no annealing)")
    report("Random agent", base, "Random", check={})
    report("Q-learning (defaults)", base, check={})

    # ----- (b) epsilon -----
    print("\n(b) epsilon (alpha 0.2)")
    eps = {e: experiment(epsilon=e) for e in [0.0, 0.01, 0.1, 0.5, 0.99, 1.0]}
    for e, o in eps.items():
        report(f"epsilon = {e}", o, check={"epsilon": e})
    plots.plot_cumulative({f"ε = {e}": eps[e]["Q"] for e in [0.01, 0.5, 0.99]}, base["Random"], best,
                          "Q-learning, exploration rate ε (α = 0.2)", os.path.join(MEDIA, "p2b_epsilon.png"))
    plots.plot_cumulative({f"ε = {e}": eps[e]["Q"] for e in [0.0, 0.01, 1.0]}, base["Random"], best,
                          "The two extremes: ε = 0 and ε = 1", os.path.join(MEDIA, "p2b_extremes.png"))

    # ----- (c) alpha -----
    print("\n(c) alpha (epsilon 0.1)")
    alp = {a: experiment(alpha=a) for a in [0.01, 0.5, 0.99]}
    for a, o in alp.items():
        report(f"alpha = {a}", o, check={"alpha": a})
    plots.plot_cumulative({f"α = {a}": alp[a]["Q"] for a in alp}, base["Random"], best,
                          "Q-learning, learning rate α (ε = 0.1)", os.path.join(MEDIA, "p2c_alpha.png"))

    # ----- (d) exploration scheme -----
    print("\n(d) exploration scheme")
    soft = experiment(explore="softmax")
    report("uniform (epsilon-greedy, epsilon 0.1)", base)
    report("softmax (temperature 0.2)", soft, check={"explore": "softmax"})
    plots.plot_cumulative({"uniform (ε-greedy, ε = 0.1)": base["Q"], "softmax (β = 0.2)": soft["Q"]}, base["Random"], best,
                          "Exploration scheme", os.path.join(MEDIA, "p2d_explore.png"))
    for q in [0.0, -0.1, -0.5, -1.0]:
        p = np.exp(np.array([q, 0, 0, 0]) / 0.2)
        print(f"    softmax: one action at Q = {q:+.1f}, three at 0 -> its probability {p[0] / p.sum():.3f}")

    # ----- (e) annealing -----
    print("\n(e) annealing")
    ann = experiment(anneal=True)
    report("no annealing", base)
    report("annealing", ann, check={"anneal": True})
    t, e = EPISODES * STEPS, EPISODES
    print(f"    after {e} episodes, even if all {t} steps are used: epsilon and alpha divided by at most "
          f"{1 + (t / 1000) * (e + 1) / 2000:.2f}")
    plots.plot_cumulative({"annealing off": base["Q"], "annealing on": ann["Q"]}, base["Random"], best,
                          "Annealing (ε and α decay)", os.path.join(MEDIA, "p2e_anneal.png"))
    plots.plot_schedule(os.path.join(MEDIA, "p2e_schedule.png"))
    for flag in [False, True]:                  # the demo's default `-m learning` mode: 500 episodes of 200 steps
        mdp = make_mdp()
        agent = make_agent(mdp, anneal=flag)
        seed(SEED)
        tag = "on" if flag else "off"
        ends, lengths, snaps, restore = watch_learning(mdp, agent, tag)
        with capture_window(os.path.join(MEDIA, f"p2e_learning_{tag}.png"), wait_for_esc=False):
            mdp.visualize_learning(agent, delay=0, num_ep=500, num_steps=200)
        restore()
        print(f"    learning visualizer, anneal {flag}, per block of 100 episodes "
              f"(goal / lava / timeout %, median steps of the episodes that reached the goal):")
        for b in range(0, 500, 100):
            e_, l_ = ends[b:b + 100], lengths[b:b + 100]
            gl = [n_ for n_, x in zip(l_, e_) if x == "goal"]
            print(f"        episodes {b + 1:3d}-{b + 100:3d}: {e_.count('goal'):3d} / {e_.count('lava'):3d} / "
                  f"{e_.count('timeout'):3d}   median steps to the goal "
                  f"{np.median(gl) if gl else float('nan'):.0f}   episodes with exactly 20 steps (shortest route) "
                  f"{sum(n_ == 20 for n_ in gl)}")
        for ep_, t_, eps_, al_ in snaps:
            print(f"        frame after episode {ep_}: {t_} steps so far, epsilon {eps_:.4f}, alpha {al_:.4f} "
                  f"(divided by {AGENT['epsilon'] / eps_:.2f})")
        s0 = mdp.get_init_state()
        print(f"    learning visualizer (500 episodes), anneal {flag}: epsilon {agent.epsilon:.4f}, alpha {agent.alpha:.4f} "
              f"(divided by {AGENT['epsilon'] / agent.epsilon:.2f}), "
              f"steps {agent.step_number}, episodes that reached a terminal {agent.episode_number}, "
              f"max Q at start {agent.get_max_q_value(s0):.3f}, frames saved after episodes {SNAPSHOTS}")

    # ----- (f) boxed in -----
    print("\n(f) start boxed in by walls (1,2), (2,2) added to the default walls, which include (2,1)")
    boxed = dict(walls=DEFAULT_WALLS + [(1, 2), (2, 2)])
    fb = experiment(mdp_kw=boxed)
    report("Random agent", fb, "Random")
    report("Q-learning", fb)
    print(f"    every episode's reward: Q {np.unique(fb['Q'])}, random {np.unique(fb['Random'])}")
    plots.plot_cumulative({"Q-learning": fb["Q"]}, fb["Random"], None,
                          "Start boxed in by walls", os.path.join(MEDIA, "p2f_boxed.png"), per_episode=False)
    mdp = make_mdp(**boxed)
    agent = make_agent(mdp)
    seed(SEED)
    hist = []
    with contextlib.redirect_stdout(io.StringIO()):
        for ep in range(EPISODES):
            run_single_agent_on_mdp(agent, mdp, episodes=1, steps=STEPS)
            s0 = mdp.get_init_state()
            hist.append([agent.get_q_value(s0, a) for a in mdp.get_actions()])
    print("    Q(start, a) after 1, 5, 20, 60 episodes: " + "; ".join(
        f"{k}: " + ", ".join(f"{q:.3f}" for q in hist[k - 1]) for k in [1, 5, 20, 60]))
    plots.plot_boxed_q(np.array(hist), mdp.get_actions(), os.path.join(MEDIA, "p2f_q.png"))
    with capture_window(os.path.join(MEDIA, "p2f_grid.png")):
        mdp.visualize_policy_values(lambda s: agent.get_max_q_action(s), lambda s: agent.get_max_q_value(s))
