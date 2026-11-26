import numpy as np
from pettingzoo import make


ENVIRONMENT = "atari/pong-v3"
PLAYERS = ("first_0", "second_0")  # Atari puts first_0 on the right.
ACTION_NAMES = ("Stay", "Fire", "Up", "Down", "Fire + Up", "Fire + Down")
SIZE = 40
FRAME_SKIP = 4
POINTS_TO_WIN = 21


def prepare_frame(observation):
    # The green channel distinguishes the ball, the paddles and the background.
    field = observation[34:194, :, 1]
    gray = np.maximum(field, 72) - 72
    gray[(field == 130) | (field == 186)] = 128
    # Keep the brightest pixel in each 4 × 4 square so a small ball stays visible.
    return gray.reshape(SIZE, 4, SIZE, 4).max(axis=(1, 3))


def update_state(frame, on_left, previous_state=None):
    if on_left:
        frame = frame[:, ::-1]

    if previous_state is None:
        return np.repeat(frame[:, :, None], 4, axis=2)
    return np.concatenate((previous_state[:, :, 1:], frame[:, :, None]), axis=2)


class AtariSet:
    def __init__(self):
        self.env = make("parallel", ENVIRONMENT)

    def reset(self, seed, first_on_left):
        self.first_on_left = first_on_left
        self.first_player = PLAYERS[int(first_on_left)]
        self.second_player = PLAYERS[int(not first_on_left)]
        observations, _ = self.env.reset(seed=seed)
        return observations["first_0"]

    def step(self, first_action, second_action):
        actions = {self.first_player: first_action, self.second_player: second_action}
        latest = None
        reward = 0.0
        for _ in range(FRAME_SKIP):
            previous = latest
            observations, rewards, terminations, truncations, _ = self.env.step(actions)
            latest = observations["first_0"]
            reward += rewards[self.first_player]
            terminated = any(terminations.values())
            truncated = any(truncations.values())
            if terminated or truncated:
                break

        if previous is not None:
            latest = np.maximum(previous, latest)
        return latest, reward, terminated, truncated

    def score(self):
        ram = self.env.unwrapped.ale.getRAM()
        right_score = int(ram[14])
        left_score = int(ram[13])
        if self.first_on_left:
            return left_score, right_score
        return right_score, left_score

    def close(self):
        self.env.close()
