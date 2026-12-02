"""
Deep Q-Learning from Pixels from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - preprocess
import torch

def preprocess(frame, top=18):
    """
    Convert a raw RGB frame into an 84x84 grayscale image.

    Processing pipeline:
        1. Convert the RGB frame to float32.
        2. Convert RGB values to grayscale using luminance weights.
        3. Down-sample to 110x84 using nearest-neighbour interpolation.
        4. Crop 84 rows starting from the specified top position.
        5. Round pixel values and convert to uint8.

    Args:
        frame: RGB image as a NumPy uint8 array of shape (H, W, 3).
        top: Starting row of the 84x84 playing-area crop (default: 18).

    Returns:
        torch.Tensor: Grayscale image of shape (84, 84), dtype torch.uint8.
    """
    # Convert the input frame to a float32 tensor.
    frame = torch.as_tensor(frame, dtype=torch.float32)

    # Obtain the original frame dimensions.
    H, W, C = frame.shape

    # Convert RGB to grayscale using luminance weights.
    gray = (
        0.299 * frame[:, :, 0]
        + 0.587 * frame[:, :, 1]
        + 0.114 * frame[:, :, 2]
    )

    # Compute nearest-neighbour source indices for 110x84 resizing.
    row_indices = (torch.arange(110, device=frame.device) * H) // 110
    col_indices = (torch.arange(84, device=frame.device) * W) // 84

    # Down-sample the grayscale image to 110x84.
    resized = gray[row_indices[:, None], col_indices[None, :]]

    # Crop the 84x84 playing area.
    cropped = resized[top:top + 84, :]

    # Round pixel values and convert to uint8.
    return cropped.round().to(torch.uint8)

# Step 2 - skip_frames
def skip_frames(game, action, k=4):
    """
    Repeat an action for up to k consecutive frames.

    Stops early if the game ends and returns the screen after
    the last frame played.

    Args:
        game: CatchGame environment with step() and screen() methods.
        action: Action to execute during each frame.
        k: Maximum number of frames to advance (default: 4).

    Returns:
        tuple: (last_screen, total_reward, done)
            last_screen: Screen after the last frame played.
            total_reward: Sum of rewards across all executed frames.
            done: Whether the game has ended.
    """
    total_reward = 0
    done = False

    # Repeat the same action for up to k frames.
    for _ in range(k):
        reward, done = game.step(action)

        # Accumulate rewards from each executed frame.
        total_reward += reward

        # Stop immediately when the game ends.
        if done:
            break

    # Return the screen after the last frame played.
    return game.screen(), total_reward, done

# Step 3 - clip_reward
def clip_reward(r):
    """
    Clip a reward to its sign for DQN training.

    Args:
        r: Reward value (Python or NumPy scalar).

    Returns:
        float: 1.0 if positive, -1.0 if negative, or 0.0 if zero.
    """
    if r > 0:
        return 1.0
    elif r < 0:
        return -1.0
    else:
        return 0.0

# Step 4 - phi
def phi(frames, m=4):
    """
    Stack the most recent m preprocessed frames into a single tensor.

    If fewer than m frames are available, repeat the earliest frame
    at the beginning to produce a fixed-size input.

    Args:
        frames: Non-empty list of preprocessed frame tensors,
                each having shape (84, 84).
        m: Number of frames to stack (default: 4).

    Returns:
        torch.Tensor: Stacked frames of shape (m, 84, 84),
                      preserving the original frame dtype.
    """
    if not frames:
        raise ValueError("frames must contain at least one frame.")

    if m <= 0:
        raise ValueError("m must be a positive integer.")

    # Select the most recent m frames.
    selected_frames = list(frames[-m:])

    # Repeat the earliest available frame if fewer than m frames exist.
    if len(selected_frames) < m:
        padding = [selected_frames[0]] * (m - len(selected_frames))
        selected_frames = padding + selected_frames

    # Stack frames from oldest to newest.
    return torch.stack(selected_frames, dim=0)

# Step 5 - DQN
import torch.nn as nn
import torch.nn.functional as F


class DQN(nn.Module):
    """
    Deep Q-Network (DQN) based on the 2013 DeepMind Atari architecture.

    Architecture:
        Input:  (B, 4, 84, 84)
        Conv1:  16 filters, 8x8 kernel, stride 4
        Conv2:  32 filters, 4x4 kernel, stride 2
        FC:     256 units with ReLU activation
        Output: One linear Q-value per available action.
    """

    def __init__(self, n_actions):
        """
        Initialize the Deep Q-Network.

        Args:
            n_actions (int): Number of available actions.
        """
        super().__init__()

        # First convolutional layer:
        # 4 input channels -> 16 output channels.
        self.conv1 = nn.Conv2d(
            4, 16,
            kernel_size=8,
            stride=4
        )

        # Second convolutional layer:
        # 16 input channels -> 32 output channels.
        self.conv2 = nn.Conv2d(
            16, 32,
            kernel_size=4,
            stride=2
        )

        # Fully connected layer:
        # 32 feature maps of size 9x9 -> 256 hidden units.
        self.fc = nn.Linear(32 * 9 * 9, 256)

        # Output layer: one Q-value for each available action.
        self.out = nn.Linear(256, n_actions)

    def forward(self, x):
        """
        Compute Q-values for all available actions.

        Args:
            x (torch.Tensor): Batch of stacked frames with shape
                              (B, 4, 84, 84), either uint8 or float32.

        Returns:
            torch.Tensor: Q-values with shape (B, n_actions).
        """
        # Normalize pixel values to the range [0, 1].
        x = x.float() / 255.0

        # First convolution followed by ReLU activation.
        x = F.relu(self.conv1(x))

        # Second convolution followed by ReLU activation.
        x = F.relu(self.conv2(x))

        # Flatten convolutional feature maps.
        x = x.view(x.size(0), -1)

        # Fully connected layer followed by ReLU activation.
        x = F.relu(self.fc(x))

        # Return Q-values for all actions (no output activation).
        return self.out(x)

# Step 6 - epsilon_schedule
def epsilon_schedule(t, anneal_steps, start=1.0, end=0.1):
    """
    Calculate epsilon using a linear exploration schedule.

    Epsilon decreases linearly from start to end over anneal_steps.
    After the annealing period, epsilon remains fixed at end.

    Args:
        t: Number of agent steps completed so far.
        anneal_steps: Total number of steps in the annealing period.
        start: Initial epsilon value (default: 1.0).
        end: Final epsilon value (default: 0.1).

    Returns:
        float: Epsilon value at the current agent step.
    """
    # Handle zero or negative annealing durations.
    if anneal_steps <= 0:
        return float(end)

    # Keep epsilon at its final value after annealing.
    if t >= anneal_steps:
        return float(end)

    # Linearly interpolate between start and end.
    epsilon = start + (end - start) * t / anneal_steps

    return float(epsilon)

# Step 7 - select_action
def select_action(net, state, epsilon, n_actions, generator):
    """
    Select an action using the epsilon-greedy behaviour policy.

    With probability epsilon, select a random action.
    Otherwise, select the action with the highest predicted Q-value.

    Args:
        net: Deep Q-Network used to predict action values.
        state: Stacked state tensor of shape (4, 84, 84).
        epsilon: Probability of selecting a random action.
        n_actions: Total number of available actions.
        generator: PyTorch random number generator for reproducibility.

    Returns:
        int: Selected action index.
    """
    # Draw a random value to decide between exploration and exploitation.
    u = torch.rand(1, generator=generator).item()

    # Exploration: select a random action without calling the network.
    if u < epsilon:
        return int(
            torch.randint(
                n_actions,
                (1,),
                generator=generator
            ).item()
        )

    # Exploitation: choose the action with the highest predicted Q-value.
    with torch.no_grad():
        q_values = net(state.unsqueeze(0))

    # argmax selects the lowest index when multiple actions share
    # the maximum Q-value.
    return int(q_values.argmax(dim=1).item())

# Step 8 - ReplayMemory
class ReplayMemory:
    """
    Experience replay memory that stores the most recent transitions.

    Each transition consists of:
        (state, action, reward, next_state, terminal)

    The memory uses a circular-buffer mechanism. Once its capacity
    is reached, new transitions overwrite the oldest transitions.
    """

    def __init__(self, capacity):
        """
        Initialize the replay memory.

        Args:
            capacity (int): Maximum number of transitions to store.
        """
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer.")

        self.capacity = capacity
        self.data = []
        self.pos = 0

    def __len__(self):
        """Return the number of transitions currently stored."""
        return len(self.data)

    def push(self, state, action, reward, next_state, terminal):
        """
        Store a transition in the replay memory.

        If the memory is full, overwrite the oldest transition.

        Args:
            state: Current state tensor.
            action: Action taken.
            reward: Reward received.
            next_state: State resulting from the action.
            terminal: Whether the episode has terminated.
        """
        # Store the transition as a tuple.
        transition = (state, action, reward, next_state, terminal)

        # Append new transitions until the memory reaches capacity.
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            # Overwrite the oldest transition using circular indexing.
            self.data[self.pos] = transition

        # Advance the write position and wrap around when necessary.
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, generator):
        """
        Sample a uniformly random minibatch without replacement.

        Args:
            batch_size (int): Number of transitions to sample.
            generator (torch.Generator): Random generator for
                                         reproducible sampling.

        Returns:
            tuple:
                states:      Tensor of shape (B, 4, 84, 84).
                actions:     torch.int64 tensor of shape (B,).
                rewards:     torch.float32 tensor of shape (B,).
                next_states: Tensor of shape (B, 4, 84, 84).
                terminals:   torch.bool tensor of shape (B,).
        """
        if batch_size <= 0 or batch_size > len(self):
            raise ValueError(
                "batch_size must be positive and cannot exceed "
                "the number of stored transitions."
            )

        # Generate random indices without replacement.
        idx = torch.randperm(
            len(self),
            generator=generator
        )[:batch_size]

        # Retrieve the sampled transitions in their selected order.
        batch = [self.data[i] for i in idx.tolist()]

        # Separate transitions into individual components.
        states, actions, rewards, next_states, terminals = zip(*batch)

        # Convert the sampled components into appropriately typed tensors.
        states = torch.stack(states)
        actions = torch.tensor(actions, dtype=torch.int64)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.stack(next_states)
        terminals = torch.tensor(terminals, dtype=torch.bool)

        return states, actions, rewards, next_states, terminals

# Step 9 - q_targets
def q_targets(net, rewards, next_states, terminals, gamma):
    """
    Compute Q-learning targets using the online Deep Q-Network.

    Terminal transitions use their immediate reward only.
    Non-terminal transitions include the discounted maximum
    predicted Q-value of the next state.

    Target computation is performed without gradient tracking.

    Args:
        net: The DQN being trained.
        rewards: Float tensor of shape (B,).
        next_states: Batch of next states with shape (B, 4, 84, 84).
        terminals: Boolean tensor of shape (B,).
        gamma: Discount factor for future rewards.

    Returns:
        torch.Tensor: Float tensor of Q-learning targets with shape (B,).
    """
    # Compute targets without tracking gradients.
    with torch.no_grad():

        # Predict Q-values for all actions in the next states.
        next_q_values = net(next_states)

        # Select the maximum predicted Q-value for each next state.
        max_next_q_values = next_q_values.max(dim=1).values

        # Ensure rewards and terminal flags are on the network's device.
        rewards = rewards.to(
            device=next_q_values.device,
            dtype=torch.float32
        )

        terminals = terminals.to(
            device=next_q_values.device,
            dtype=torch.bool
        )

        # Create a mask: 1 for non-terminal states, 0 for terminal states.
        non_terminal_mask = (~terminals).float()

        # Calculate the Q-learning targets.
        targets = (
            rewards
            + gamma * max_next_q_values * non_terminal_mask
        )

    return targets.float()

# Step 10 - dqn_update
def dqn_update(net, optimizer, batch, gamma):
    """
    Perform one Deep Q-Network optimization step on a replay minibatch.

    The update minimizes the mean squared error between the predicted
    Q-values of the selected actions and their Bellman targets.

    Args:
        net: Deep Q-Network being trained.
        optimizer: Optimizer used to update the network parameters
                   (RMSProp as specified in the project).
        batch: Tuple containing:
            states:      Batch of current states.
            actions:     Actions taken in those states.
            rewards:     Rewards received.
            next_states: Batch of next states.
            terminals:   Boolean terminal-state indicators.
        gamma: Discount factor for future rewards.

    Returns:
        float: Mean squared error loss before the optimization step.
    """
    # Unpack the replay minibatch.
    states, actions, rewards, next_states, terminals = batch

    # Compute Bellman targets using the same network being trained.
    # q_targets() handles terminal states and disables target gradients.
    y = q_targets(net, rewards, next_states, terminals, gamma)

    # Predict Q-values for all available actions in the current states.
    q_values = net(states)

    # Extract the Q-value corresponding to the action taken in each state.
    q = q_values.gather(1, actions.long().unsqueeze(1)).squeeze(1)

    # Calculate the mean squared error between targets and predictions.
    loss = ((y - q) ** 2).mean()

    # Save the loss before updating the network parameters.
    loss_value = float(loss.item())

    # Clear gradients from the previous optimization step.
    optimizer.zero_grad()

    # Backpropagate the loss through the network.
    loss.backward()

    # Update network parameters using the optimizer.
    optimizer.step()

    # Return the loss as a Python float.
    return loss_value

# Step 11 - play_episode
def play_episode(game, net, epsilon, generator, k=4):
    """
    Play one complete Catch game episode using an epsilon-greedy policy.

    The agent observes a state every k frames, selects an action,
    and receives the screen after the skipped frames have been played.

    Args:
        game: CatchGame environment.
        net: Deep Q-Network used for action selection. Can be None
             when epsilon=1.0 (pure random policy).
        epsilon: Probability of selecting a random action.
        generator: PyTorch random number generator for reproducibility.
        k: Number of frames to skip per agent action (default: 4).

    Returns:
        tuple:
            score (float or numeric): Total unclipped game reward.
            states (list): Stacked state tensors observed by the agent,
                           each having shape (4, 84, 84).
    """
    # Reset the environment and preprocess the initial screen.
    frames = [preprocess(game.reset())]

    # Initialize the actual, unclipped episode score.
    score = 0

    # Store the states observed by the agent during the episode.
    states = []

    done = False

    # Continue until the game terminates.
    while not done:

        # Construct the current state from the latest four frames.
        state = phi(frames)

        # Record the state on which the agent will act.
        states.append(state)

        # Select an action using the epsilon-greedy behaviour policy.
        action = select_action(
            net,
            state,
            epsilon,
            len(game.ACTIONS),
            generator
        )

        # Execute the action for up to k frames.
        screen, reward, done = skip_frames(game, action, k)

        # Accumulate the real, unclipped game reward.
        score += reward

        # Preprocess the screen returned after the skipped frames.
        frames.append(preprocess(screen))

    # Return the actual episode score and all observed states.
    return score, states

# Step 12 - average_max_q
def average_max_q(net, states):
    """
    Calculate the average maximum predicted Q-value across held-out states.

    Args:
        net: Trained Deep Q-Network.
        states: Tensor of held-out states with shape (n, 4, 84, 84).

    Returns:
        float: Mean of the maximum predicted Q-values across all states.
    """
    # Disable gradient tracking during evaluation.
    with torch.no_grad():

        # Compute Q-values for all actions across the held-out states.
        q_values = net(states)

        # Find the maximum Q-value for each state.
        max_q_values = q_values.max(dim=1).values

        # Calculate the average maximum Q-value.
        avg_q = max_q_values.mean()

    # Return the result as a Python float.
    return float(avg_q.item())

# Step 13 - deep_q_learning
import numpy as np


def deep_q_learning(
    n_steps,
    capacity,
    heldout,
    seed=0,
    k=4,
    gamma=0.95,
    lr=2.5e-4,
    anneal_steps=2000,
    batch_size=32,
    eval_every=500,
    eval_episodes=10
):
    """
    Train a Deep Q-Network using experience replay.

    The agent learns from pixel observations using an epsilon-greedy
    policy, frame skipping, clipped rewards, and RMSProp optimization.

    Periodically evaluates the agent using:
        1. Average unclipped reward per episode.
        2. Average maximum predicted Q-value on held-out states.

    Args:
        n_steps: Total number of agent steps to perform.
        capacity: Maximum replay memory capacity.
        heldout: Fixed tensor of held-out states for evaluation.
        seed: Random seed (default: 0).
        k: Number of frames per agent action (default: 4).
        gamma: Discount factor (default: 0.95).
        lr: RMSProp learning rate (default: 2.5e-4).
        anneal_steps: Epsilon annealing duration (default: 2000).
        batch_size: Replay minibatch size (default: 32).
        eval_every: Evaluation interval in agent steps (default: 500).
        eval_episodes: Number of episodes per evaluation (default: 10).

    Returns:
        dict: Contains the trained network, evaluation history,
              replay memory, number of updates, and completed episodes.
    """
    # Set up reproducibility.
    torch.manual_seed(seed)

    # Initialize the Deep Q-Network.
    net = DQN(len(CatchGame.ACTIONS))

    # Initialize RMSProp optimizer.
    optimizer = torch.optim.RMSprop(
        net.parameters(),
        lr=lr
    )

    # Initialize the random generator for training.
    g = torch.Generator().manual_seed(seed)

    # Initialize experience replay memory.
    memory = ReplayMemory(capacity)

    # Initialize the Catch environment.
    game = CatchGame(seed)

    # Initialize training counters.
    t = 0
    updates = 0
    episodes = 0

    # Store evaluation measurements throughout training.
    history = []

    # Train until the specified number of agent steps is reached.
    while t < n_steps:

        # Reset the environment and preprocess the initial screen.
        frames = [preprocess(game.reset())]

        # Construct the initial stacked state.
        state = phi(frames)

        done = False

        # Play the current episode until termination or the step budget.
        while not done and t < n_steps:

            # Calculate the current exploration probability.
            epsilon = epsilon_schedule(t, anneal_steps)

            # Select an action using the epsilon-greedy policy.
            action = select_action(
                net,
                state,
                epsilon,
                len(game.ACTIONS),
                g
            )

            # Execute the action for k frames.
            screen, reward, done = skip_frames(
                game,
                action,
                k
            )

            # Preprocess the resulting screen.
            frames.append(preprocess(screen))

            # Construct the next stacked state.
            next_state = phi(frames)

            # Store the transition with its clipped training reward.
            memory.push(
                state,
                action,
                clip_reward(reward),
                next_state,
                done
            )

            # Move to the next state.
            state = next_state

            # Perform one DQN update when enough transitions are available.
            if len(memory) >= batch_size:
                batch = memory.sample(batch_size, g)

                dqn_update(
                    net,
                    optimizer,
                    batch,
                    gamma
                )

                updates += 1

            # Advance the agent-step counter.
            t += 1

            # Periodically evaluate the current network.
            if t % eval_every == 0:

                # Collect unclipped rewards from independent evaluation games.
                eval_rewards = []

                # Use a fresh, reproducible generator for this evaluation.
                e = torch.Generator().manual_seed(seed + 1)

                for i in range(eval_episodes):

                    # Create a separate environment for each evaluation episode.
                    eval_game = CatchGame(10_000 + i)

                    # Play using a fixed epsilon of 0.05.
                    reward, _ = play_episode(
                        eval_game,
                        net,
                        0.05,
                        e,
                        k
                    )

                    eval_rewards.append(reward)

                # Calculate the average evaluation reward.
                avg_reward = float(np.mean(eval_rewards))

                # Calculate the average maximum predicted Q-value.
                avg_max_q = average_max_q(net, heldout)

                # Record the evaluation results.
                history.append({
                    "step": t,
                    "avg_reward": avg_reward,
                    "avg_max_q": avg_max_q
                })

        # Count the episode only if the game actually terminated.
        if done:
            episodes += 1

    # Return the trained network and experiment statistics.
    return {
        "net": net,
        "history": history,
        "memory": memory,
        "updates": updates,
        "episodes": episodes
    }

# Step 14 - replay_experiment
def replay_experiment(
    n_steps=4000,
    seed=0,
    capacity=2000,
    eval_every=500,
    eval_episodes=10,
    n_heldout=500
):
    """
    Compare Deep Q-Learning with and without experience replay.

    The experiment:
        1. Collects held-out states using a random policy before training.
        2. Measures the random policy's average episode reward.
        3. Trains one agent with a replay memory of the specified capacity.
        4. Trains another agent with a memory of only 32 transitions.

    Both training runs use the same number of agent steps and evaluation
    settings, allowing their performance to be compared fairly.

    Args:
        n_steps: Number of agent steps for each training run.
        seed: Random seed for reproducibility.
        capacity: Replay memory capacity for the agent with replay.
        eval_every: Number of agent steps between evaluations.
        eval_episodes: Number of episodes per evaluation.
        n_heldout: Number of held-out states collected before training.

    Returns:
        dict: Experiment results containing:
            heldout: Fixed tensor of held-out states.
            random_score: Average reward of the random policy.
            runs: Results from both training configurations.
    """

    # ---------------------------------------------------------
    # 1. Collect held-out states using the random policy.
    # ---------------------------------------------------------

    h = torch.Generator().manual_seed(seed + 2)

    heldout_states = []
    i = 0

    # Collect complete episodes until enough held-out states exist.
    while len(heldout_states) < n_heldout:

        _, states = play_episode(
            CatchGame(20_000 + i),
            None,
            1.0,
            h
        )

        heldout_states.extend(states)
        i += 1

    # Keep exactly the first n_heldout states.
    heldout = torch.stack(heldout_states[:n_heldout])

    # ---------------------------------------------------------
    # 2. Evaluate the random policy.
    # ---------------------------------------------------------

    e = torch.Generator().manual_seed(seed + 1)

    random_scores = [
        play_episode(
            CatchGame(10_000 + i),
            None,
            1.0,
            e
        )[0]
        for i in range(eval_episodes)
    ]

    # Calculate the mean unclipped episode reward.
    random_score = float(np.mean(random_scores))

    # ---------------------------------------------------------
    # 3. Train an agent WITH experience replay.
    # ---------------------------------------------------------

    with_replay = deep_q_learning(
        n_steps,
        capacity,
        heldout,
        seed=seed,
        eval_every=eval_every,
        eval_episodes=eval_episodes
    )

    # ---------------------------------------------------------
    # 4. Train an agent WITHOUT experience replay.
    # ---------------------------------------------------------

    # A capacity of 32 stores only one training minibatch.
    without_replay = deep_q_learning(
        n_steps,
        32,
        heldout,
        seed=seed,
        eval_every=eval_every,
        eval_episodes=eval_episodes
    )

    # ---------------------------------------------------------
    # 5. Return the complete experiment results.
    # ---------------------------------------------------------

    return {
        "heldout": heldout,
        "random_score": random_score,
        "runs": {
            "with replay": with_replay,
            "without replay": without_replay
        }
    }

