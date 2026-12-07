"""
Shared setup for SYDE 572 Assignment 5.

Everything here runs the course's simple_rl demos (github.com/neevparikh/simple_rl, commit bae31b5) unmodified:
    * the gridworlds are built with each demo's own generate_MDP, so the MDPs are exactly the ones the demos build;
    * the pygame windows are drawn by the library's own visualizer and saved to PNG instead of shown on screen.

Two small shims are needed to run the 2020 library on Python 3.9:
    * time.clock was removed in Python 3.8; simple_rl.run_experiments still calls it -> alias it to perf_counter;
    * the visualizer waits for an <esc> key press (and the learning view for <enter> on the console);
      capture_window() saves the frame and answers for us.

Set SIMPLE_RL_PATH to the cloned repository (default: a simple_rl/ folder next to the website repository).
"""

import builtins
import contextlib
import importlib.util
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "..", "media")
os.makedirs(MEDIA, exist_ok=True)
SIMPLE_RL = os.environ.get("SIMPLE_RL_PATH", os.path.join(HERE, "..", "..", "..", "simple_rl"))

time.clock = time.perf_counter                               # Python 3.8+ shim (see above)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")            # draw off-screen
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"
sys.path.insert(0, os.path.abspath(SIMPLE_RL))

import warnings                                              # noqa: E402
warnings.filterwarnings("ignore", category=SyntaxWarning)    # 'is' with literals inside the library

import pygame                                                # noqa: E402


def load_demo(name):
    """Import one of simple_rl's example scripts as a module (its main() is not run)."""
    path = os.path.join(SIMPLE_RL, "examples", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed(s):
    """simple_rl draws from both `random` (transitions, VI's sampled model, tie-breaks) and numpy (exploration)."""
    random.seed(s)
    np.random.seed(s)


@contextlib.contextmanager
def capture_window(fname, wait_for_esc=True):
    """Inside this block, the pygame window the library shows is saved to fname.

    wait_for_esc=True  for the windows that sit waiting for <esc> (policy / value views): save the first frame and
                       press <esc> so the call returns.
    wait_for_esc=False for the learning view, which runs its episodes and returns by itself: save its last frame.
    The learning view ends with input("Press anything to quit"); that prompt is answered with an empty line.
    """
    real_flip = pygame.display.flip

    def flip():
        real_flip()
        surface = pygame.display.get_surface()
        if surface is not None:
            pygame.image.save(surface, fname)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))

    if wait_for_esc:
        pygame.display.flip = flip
    real_input, builtins.input = builtins.input, (lambda prompt="": "")
    pygame.init()
    pygame.event.clear()
    try:
        yield
        if not wait_for_esc:
            pygame.image.save(pygame.display.get_surface(), fname)
    finally:
        pygame.display.flip = real_flip
        builtins.input = real_input
        pygame.init()                                        # the visualizer calls pygame.quit() on <esc>
        pygame.event.clear()                                 # drop an <esc> nobody read, or the next window exits
