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

