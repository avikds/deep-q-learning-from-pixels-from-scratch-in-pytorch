# Deep Q-Learning from Pixels from Scratch in PyTorch

Playing Atari with Deep Reinforcement Learning (Mnih, Kavukcuoglu, Silver, Graves, Antonoglou, Wierstra and Riedmiller, 2013), rebuilt in PyTorch. No Atari emulator is available, so the project gives you a small Atari-style pixel game, Catch, that draws a 210 x 160 colour screen every frame, and you build the paper's whole pipeline on top of it. Turn raw frames into the network's input the way the paper does: gray-scale, down-sample to 110 x 84, crop the 84 x 84 playing area and stack the last 4 frames. Repeat each action on 4 frames (frame skipping), clip rewards to -1, 0 or +1, and build the paper's Deep Q-Network: 16 filters of 8 x 8 with stride 4, 32 filters of 4 x 4 with stride 2, 256 rectifier units and one output per action, so one forward pass gives every action's value. Then write experience replay and the paper's deep Q-learning algorithm: an epsilon-greedy behaviour policy annealed from 1 to 0.1, one RMSProp step per agent step on a random minibatch of 32 stored transitions, and targets computed with the same network. The final script trains the agent from pixels with replay and without it on the same budget, and reports the two measurements the paper plots: the average reward per episode and the average maximum predicted Q on a fixed set of held-out states.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** preprocess
- [x] **2.** skip_frames
- [x] **3.** clip_reward
- [x] **4.** phi
- [x] **5.** DQN
- [x] **6.** epsilon_schedule
- [x] **7.** select_action
- [x] **8.** ReplayMemory
- [x] **9.** q_targets
- [x] **10.** dqn_update
- [x] **11.** play_episode
- [x] **12.** average_max_q
- [x] **13.** deep_q_learning
- [x] **14.** replay_experiment

---

Built on Deep-ML.
