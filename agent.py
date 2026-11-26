from collections import deque

import numpy as np
import tensorflow as tf

from game import ACTION_NAMES, SIZE


BATCH_SIZE = 32
REPLAY_CAPACITY = 12_000
GAMMA = 0.99


def create_model():
    return tf.keras.Sequential([
        tf.keras.Input(shape=(SIZE, SIZE, 4), dtype="uint8"),
        tf.keras.layers.Rescaling(1 / 255.0),
        tf.keras.layers.Conv2D(8, 5, strides=2, activation="relu"),
        tf.keras.layers.Conv2D(16, 3, strides=2, activation="relu"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(len(ACTION_NAMES)),
    ])


@tf.function(reduce_retracing=True)
def predict(model, states):
    return model(states, training=False)


def choose_action(model, state, rng, epsilon=0.0):
    if model is None or (epsilon > 0 and rng.random() < epsilon):
        return int(rng.integers(len(ACTION_NAMES)))

    values = predict(model, state[None]).numpy()[0]
    return int(np.argmax(values))


def sample_batch(memory, rng):
    indices = rng.choice(len(memory), size=BATCH_SIZE, replace=False)
    states = []
    actions = []
    rewards = []
    next_states = []
    terminal_states = []
    for index in indices:
        state, action, reward, next_state, ended = memory[int(index)]
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state)
        terminal_states.append(ended)

    return (
        np.asarray(states), np.asarray(actions, dtype=np.int32),
        np.asarray(rewards, dtype=np.float32), np.asarray(next_states),
        np.asarray(terminal_states, dtype=np.float32),
    )


@tf.function(reduce_retracing=True)
def train_step(model, target_model, optimizer, batch):
    states, actions, rewards, next_states, terminal_states = batch
    next_values = model(next_states, training=False)
    next_actions = tf.argmax(next_values, axis=1, output_type=tf.int32)
    target_values = target_model(next_states, training=False)
    future_q = tf.gather(target_values, next_actions, axis=1, batch_dims=1)
    targets = rewards + GAMMA * (1.0 - terminal_states) * future_q

    with tf.GradientTape() as tape:
        values = model(states, training=True)
        chosen_q = tf.gather(values, actions, axis=1, batch_dims=1)
        loss = tf.keras.losses.Huber()(targets, chosen_q)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss


class Trainer:
    def __init__(self, model, seed, starts_from_weights):
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.target_model = tf.keras.models.clone_model(model)
        self.target_model.set_weights(model.get_weights())
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=0.0003, global_clipnorm=10.0)
        self.optimizer.build(model.trainable_variables)
        self.memory = deque(maxlen=REPLAY_CAPACITY)
        self.decisions = 0
        self.updates = 0
        self.last_loss = None
        self.start_epsilon = 0.3 if starts_from_weights else 1.0

    def action(self, state):
        progress = min(self.decisions / 35_000, 1.0)
        epsilon = self.start_epsilon + progress * (0.10 - self.start_epsilon)
        return choose_action(self.model, state, self.rng, epsilon)

    def learn(self, state, action, reward, next_state, terminated):
        self.memory.append((state, action, reward, next_state, terminated))
        self.decisions += 1

        if len(self.memory) >= 1_500 and self.decisions % 4 == 0:
            batch = sample_batch(self.memory, self.rng)
            self.last_loss = float(train_step(self.model, self.target_model, self.optimizer, batch))
            self.updates += 1

        if self.decisions % 1_000 == 0:
            self.target_model.set_weights(self.model.get_weights())
