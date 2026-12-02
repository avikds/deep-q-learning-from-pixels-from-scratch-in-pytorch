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

