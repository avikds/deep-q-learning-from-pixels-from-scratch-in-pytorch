"""
Deep Q-Learning from Pixels from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)
import model as model_module

"""Deep Q-Learning from Pixels (Mnih et al., 2013, "Playing Atari with Deep Reinforcement Learning").

Story: no Atari emulator is available, so a small Atari-style game, Catch, draws a 210 x 160 colour screen every
frame. The agent sees only those screens, the reward and the end-of-game signal. Its pipeline is the paper's:
gray-scale, down-sample to 110 x 84, crop to 84 x 84, stack the last 4 frames, act every 4th frame, clip rewards,
epsilon-greedy from 1 to 0.1, a replay memory, the paper's Deep Q-Network and one RMSProp step per agent step with
targets from the same network. The script trains it twice on the same budget, with the replay memory and without
it, and prints the paper's two training curves: the average score per episode of an epsilon = 0.05 policy and the
average maximum predicted Q on a fixed set of held-out states. Takes about three minutes on one CPU core.
"""
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CatchGame:
    """A small Atari-style game: catch the falling balls with a paddle.

    The screen is 210 x 160 RGB like the Atari 2600's: a score bar on top (one yellow block per caught ball), the
    playing field (rows 34 to 193) with a white ball and a red paddle, and a grey floor. Each call to step() is ONE
    frame. The ball falls 6 pixels a frame and drifts 2 pixels sideways, bouncing off the side walls; the paddle moves
    6 pixels a frame. A caught ball scores 10 points and a new ball drops from the top. The game is over when a ball
    is missed or when max_balls balls have come down.
    """
    H, W = 210, 160
    TOP, FIELD = 34, 160
    BALL, PAD_W, PAD_H = 8, 24, 8
    BALL_DY, BALL_DX, PAD_SPEED = 6, 2, 6
    POINTS = 10
    ACTIONS = ("NOOP", "LEFT", "RIGHT")

    def __init__(self, seed=0, max_balls=5):
        self.rng = np.random.default_rng(seed)
        self.max_balls = max_balls
        self.reset()

    def reset(self):
        """Start a new game and return its first screen."""
        self.paddle = (self.W - self.PAD_W) // 2
        self.score, self.balls, self.frames, self.done = 0, 0, 0, False
        self._drop_ball()
        return self.screen()

    def _drop_ball(self):
        self.bx = 2 * int(self.rng.integers(0, (self.W - self.BALL) // 2 + 1))
        self.by = 0
        self.vx = self.BALL_DX * int(self.rng.choice([-1, 1]))

    def step(self, action):
        """Advance one frame with action 0 (stay), 1 (left) or 2 (right). Returns (reward, done): the change in
        the game score this frame and whether the game is now over."""
        if self.done:
            raise RuntimeError("the game is over: call reset()")
        move = (0, -self.PAD_SPEED, self.PAD_SPEED)[int(action)]
        self.paddle = min(max(self.paddle + move, 0), self.W - self.PAD_W)
        self.bx += self.vx
        if self.bx < 0 or self.bx > self.W - self.BALL:
            self.vx = -self.vx
            self.bx += 2 * self.vx
        self.by += self.BALL_DY
        self.frames += 1
        reward = 0
        if self.by >= self.FIELD - self.PAD_H - self.BALL:
            self.balls += 1
            if self.bx + self.BALL > self.paddle and self.bx < self.paddle + self.PAD_W:
                reward = self.POINTS
                self.score += reward
                self.done = self.balls >= self.max_balls
                if not self.done:
                    self._drop_ball()
            else:
                self.done = True
        return reward, self.done

    def screen(self):
        """The current frame as a (210, 160, 3) uint8 RGB array."""
        s = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        s[:self.TOP] = (45, 50, 184)
        for i in range(self.score // self.POINTS):
            s[11:23, 8 + 12 * i:16 + 12 * i] = (252, 252, 84)
        s[self.TOP + self.FIELD:] = (110, 110, 110)
        y = self.TOP + self.by
        s[y:y + self.BALL, self.bx:self.bx + self.BALL] = (236, 236, 236)
        y = self.TOP + self.FIELD - self.PAD_H
        s[y:y + self.PAD_H, self.paddle:self.paddle + self.PAD_W] = (200, 72, 72)
        return s

# Make CatchGame accessible to functions defined in model.py.
model_module.CatchGame = CatchGame

def main():
    print("Settings (paper -> this script):")
    print("  input 210 x 160 RGB -> gray 110 x 84 -> 84 x 84 crop, last 4 frames stacked   (same)")
    print("  network 16 x 8x8/4, 32 x 4x4/2, 256 units, one output per action                (same; 3 actions here, 4 to 18 in the paper)")
    print("  frame skip k = 4, rewards clipped to -1/0/+1, RMSProp, minibatch 32             (same)")
    print("  training steps: 10,000,000 -> 4,000;  epsilon 1 -> 0.1 over 1,000,000 -> over 2,000")
    print("  replay memory: last 1,000,000 transitions -> last 2,000;  evaluation epsilon 0.05 (same)")
    print("  not given in the paper: gamma = 0.95, RMSProp learning rate 2.5e-4")

    game = CatchGame(seed=0)
    raw = game.reset()
    x = preprocess(raw)
    state = phi([x])
    torch.manual_seed(0)
    print(f"\nOne screen {raw.shape} {raw.dtype} -> preprocessed {tuple(x.shape)} {x.dtype} -> network input {tuple(state.shape)}")
    print(f"Deep Q-Network parameters with {len(CatchGame.ACTIONS)} actions: {sum(p.numel() for p in DQN(len(CatchGame.ACTIONS)).parameters()):,}")

    res = replay_experiment(n_steps=4000, seed=0)
    print(f"\nHeld-out states (random policy, before training): {res['heldout'].shape[0]}")
    print(f"Random policy: average score {res['random_score']:.1f} points per game (at most 50: 10 per caught ball, 5 balls)")
    print("\nTraining curves (score: average over 10 evaluation games with epsilon = 0.05; Q: average max Q on the held-out states)")
    print(f"{'step':>6} | {'with replay':^19} | {'without replay':^19}")
    print(f"{'':>6} | {'score':>8} {'avg max Q':>10} | {'score':>8} {'avg max Q':>10}")
    for a, b in zip(res["runs"]["with replay"]["history"], res["runs"]["without replay"]["history"]):
        print(f"{a['step']:>6} | {a['avg_reward']:>8.1f} {a['avg_max_q']:>10.3f} | {b['avg_reward']:>8.1f} {b['avg_max_q']:>10.3f}")

    print("\nFinal agents on 30 fresh games with epsilon = 0.05:")
    finals = {}
    for name, run in res["runs"].items():
        e = torch.Generator().manual_seed(123)
        scores = [play_episode(CatchGame(30_000 + i), run["net"], 0.05, e)[0] for i in range(30)]
        finals[name] = float(np.mean(scores))
        print(f"  {name:<15} average score {finals[name]:5.1f}   balls caught {sum(scores) // 10} of at most {5 * len(scores)}   updates {run['updates']}")
    print(f"  {'random policy':<15} average score {res['random_score']:5.1f}")
    print("  paper, Breakout: random 1.2, DQN 168 (average total reward, epsilon = 0.05)")

    net = res["runs"]["with replay"]["net"]
    print("\nPredicted value max_a Q at each decision of the replay agent, in three games (epsilon = 0.05):")
    for seed in (777, 778, 779):
        game = CatchGame(seed=seed)
        frames = [preprocess(game.reset())]
        values, done, e = [], False, torch.Generator().manual_seed(seed)
        while not done and len(values) < 24:
            s = phi(frames)
            with torch.no_grad():
                values.append(f"{float(net(s.unsqueeze(0)).max()):.2f}")
            a = select_action(net, s, 0.05, len(CatchGame.ACTIONS), e)
            screen, r, done = skip_frames(game, a)
            frames.append(preprocess(screen))
            if r:
                values.append("catch")
        values.append("game over" if done else "...")
        print("  " + " ".join(values))


if __name__ == "__main__":
    main()

