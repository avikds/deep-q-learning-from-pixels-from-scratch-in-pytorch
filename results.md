# Results

```
Settings (paper -> this script):
  input 210 x 160 RGB -> gray 110 x 84 -> 84 x 84 crop, last 4 frames stacked   (same)
  network 16 x 8x8/4, 32 x 4x4/2, 256 units, one output per action                (same; 3 actions here, 4 to 18 in the paper)
  frame skip k = 4, rewards clipped to -1/0/+1, RMSProp, minibatch 32             (same)
  training steps: 10,000,000 -> 4,000;  epsilon 1 -> 0.1 over 1,000,000 -> over 2,000
  replay memory: last 1,000,000 transitions -> last 2,000;  evaluation epsilon 0.05 (same)
  not given in the paper: gamma = 0.95, RMSProp learning rate 2.5e-4

One screen (210, 160, 3) uint8 -> preprocessed (84, 84) torch.uint8 -> network input (4, 84, 84)
Deep Q-Network parameters with 3 actions: 676,915

Held-out states (random policy, before training): 500
Random policy: average score 3.0 points per game (at most 50: 10 per caught ball, 5 balls)

Training curves (score: average over 10 evaluation games with epsilon = 0.05; Q: average max Q on the held-out states)
  step |     with replay     |   without replay
       |    score  avg max Q |    score  avg max Q
   500 |      6.0      1.271 |      5.0      2.563
  1000 |      7.0      1.408 |      1.0      1.637
  1500 |     17.0      1.594 |      5.0      1.160
  2000 |     15.0      1.298 |      4.0      0.206
  2500 |     21.0      1.488 |      6.0      0.615
  3000 |     35.0      1.512 |      3.0      1.239
  3500 |     33.0      2.002 |      7.0      0.443
  4000 |     26.0      2.112 |      9.0      1.450

Final agents on 30 fresh games with epsilon = 0.05:
  with replay     average score  30.0   balls caught 90 of at most 150   updates 3969
  without replay  average score   6.0   balls caught 18 of at most 150   updates 3969
  random policy   average score   3.0
  paper, Breakout: random 1.2, DQN 168 (average total reward, epsilon = 0.05)

Predicted value max_a Q at each decision of the replay agent, in three games (epsilon = 0.05):
  2.80 2.10 2.01 1.84 2.48 1.73 game over
  2.39 2.42 2.56 2.51 2.51 3.36 catch 2.64 1.85 2.37 1.21 1.68 2.18 catch 1.70 2.26 2.53 2.71 2.58 1.33 game over
  2.73 2.57 2.57 2.37 2.64 3.06 catch 2.66 2.02 2.17 2.40 2.68 3.00 catch 2.39 2.84 2.82 2.80 2.95 2.97 catch 2.05 2.83 3.09 ...
```
