import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from agent import Trainer, choose_action, create_model
from game import AtariSet, POINTS_TO_WIN, prepare_frame, update_state

MODELS = Path(__file__).resolve().parent / "models"
MAX_SET_DECISIONS = 6_000
REPLAY_FRAME_MS = 70
BENCHMARK_SEED = 1_000_024
BENCHMARK_MATCHES = 6
FIRE_UP_ACTION = 4
DUEL_SEED = 1_000_054


def replay_frame(observation, names, points, set_wins, first_on_left, winner=None):
    field = Image.fromarray(observation[34:194])
    frame = Image.new("RGB", (field.width, field.height + 38), "black")
    frame.paste(field, (0, 38))
    draw = ImageDraw.Draw(frame)
    left = 0 if first_on_left else 1
    right = 1 - left
    draw.text(
        (4, 0),
        f"{names[left]} {points[left]} - {points[right]} {names[right]}",
        fill="white",
    )
    draw.text((4, 13), f"Seti {set_wins[left]} - {set_wins[right]}", fill="white")
    if winner is not None:
        draw.text((4, 25), "Uzvar " + names[winner], fill="white")
    return frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=16)


def play_match(
    models,
    seed,
    first_on_left=False,
    trainer=None,
    gif=None,
    names=("A", "B"),
    fixed_action=None,
):
    game = AtariSet()
    random_moves = np.random.default_rng(seed + 1)
    set_wins = [0, 0]
    scores = []
    winner = None
    images = []
    use_first_state = trainer is not None or models[0] is not None
    use_second_state = models[1] is not None

    try:
        while max(set_wins) < 2:
            observation = game.reset(seed + len(scores), first_on_left)
            frame = prepare_frame(observation)
            first_state = (
                update_state(frame, first_on_left) if use_first_state else None
            )
            second_state = (
                update_state(frame, not first_on_left) if use_second_state else None
            )
            if gif is not None:
                images.append(
                    replay_frame(
                        observation, names, game.score(), set_wins, first_on_left
                    )
                )

            for _ in range(MAX_SET_DECISIONS):
                if trainer is None:
                    first_action = choose_action(models[0], first_state, random_moves)
                else:
                    first_action = trainer.action(first_state)
                if fixed_action is None:
                    second_action = choose_action(models[1], second_state, random_moves)
                else:
                    second_action = fixed_action
                observation, reward, terminated, truncated = game.step(
                    first_action, second_action
                )

                if use_first_state or use_second_state:
                    frame = prepare_frame(observation)
                if use_first_state:
                    next_state = update_state(frame, first_on_left, first_state)
                    if trainer is not None:
                        trainer.learn(
                            first_state, first_action, reward, next_state, terminated
                        )
                    first_state = next_state
                if use_second_state:
                    second_state = update_state(frame, not first_on_left, second_state)

                if gif is not None:
                    images.append(
                        replay_frame(
                            observation, names, game.score(), set_wins, first_on_left
                        )
                    )
                if terminated or truncated:
                    break

            points = game.score()
            scores.append(points)
            if max(points) < POINTS_TO_WIN:
                break

            set_winner = 0 if points[0] > points[1] else 1
            set_wins[set_winner] += 1
            if set_wins[set_winner] == 2:
                winner = set_winner
            if gif is not None:
                images.append(
                    replay_frame(
                        observation, names, points, set_wins, first_on_left, winner
                    )
                )
            first_on_left = not first_on_left
    finally:
        game.close()

    if gif is not None:
        durations = [REPLAY_FRAME_MS] * len(images)
        durations[-1] = 1800
        with Path(gif).open("xb") as replay_file:
            images[0].save(
                replay_file,
                format="GIF",
                save_all=True,
                append_images=images[1:],
                duration=durations,
                loop=0,
            )

    return {"winner": winner, "sets": set_wins, "scores": scores}


def print_result(result, names):
    points = ", ".join(f"{first}:{second}" for first, second in result["scores"])
    first_sets, second_sets = result["sets"]
    label = f"{names[0]} pret {names[1]}, seti {first_sets}:{second_sets} [{points}]"
    if result["winner"] is None:
        print(label, "| mačs nepabeigts", flush=True)
    else:
        print(label, "| uzvarēja", names[result["winner"]], flush=True)


def match_pair(models, names, seed, fixed_action=None):
    wins = [0, 0]
    sets = [0, 0]
    points = [0, 0]
    for first_on_left in (False, True):
        result = play_match(models, seed, first_on_left, fixed_action=fixed_action)
        print_result(result, names)
        if result["winner"] is not None:
            wins[result["winner"]] += 1
            for player in (0, 1):
                sets[player] += result["sets"][player]
                for score in result["scores"]:
                    points[player] += score[player]

    return wins, sets, points


def check_models(models, names, seed):
    wins, sets, points = match_pair(models, names, seed)
    print(
        f"Pārbaude kopā, mači {wins[0]}:{wins[1]}, seti {sets[0]}:{sets[1]}, punkti {points[0]}:{points[1]}",
        flush=True,
    )
    if sum(wins) != 2:
        return False
    if wins[0] != wins[1]:
        return wins[0] > wins[1]
    if sets[0] != sets[1]:
        return sets[0] > sets[1]
    return points[0] > points[1]


def benchmark_score(model, name, reference_model):
    opponents = (
        (reference_model, "v1", None),
        (None, "random", None),
        (None, "Fire + Up", FIRE_UP_ACTION),
    )
    completed = 0
    match_wins = 0
    set_wins = 0
    point_difference = 0
    for index, (opponent, opponent_name, fixed_action) in enumerate(opponents):
        seed = BENCHMARK_SEED + 10 * index
        wins, sets, points = match_pair(
            (model, opponent), (name, opponent_name), seed, fixed_action
        )
        completed += sum(wins)
        match_wins += wins[0]
        set_wins += sets[0]
        point_difference += points[0] - points[1]

    print(
        f"{name} kopā, pabeigti {completed}/{BENCHMARK_MATCHES}, uzvarēti mači {match_wins}, seti {set_wins}, punktu starpība {point_difference:+d}.",
        flush=True,
    )
    return completed, (match_wins, set_wins, point_difference)


def check_benchmark(models, names, reference_model):
    completed, candidate_score = benchmark_score(models[0], names[0], reference_model)
    if completed != BENCHMARK_MATCHES:
        print("Apstiprinājumam kandidātam jāpabeidz visi pārbaudes mači.", flush=True)
        return False

    _, previous_score = benchmark_score(models[1], names[1], reference_model)
    # The first score value is the number of matches won.
    return candidate_score[0] >= previous_score[0]


def check_older_versions(models, names, folder):
    candidate, previous_model = models
    candidate_name, previous_name = names
    previous_number = int(previous_name[1:])

    for version in range(previous_number, 0, -1):
        opponent_name = f"v{version}"
        if opponent_name == previous_name:
            opponent = previous_model
        else:
            opponent_path = folder / f"{opponent_name}.keras"
            if not opponent_path.is_file():
                print(f"Tiešajai pārbaudei trūkst {opponent_name}.keras.", flush=True)
                return False
            opponent = load_model(opponent_name, folder)

        for first_on_left in (False, True):
            result = play_match((candidate, opponent), DUEL_SEED, first_on_left)
            print_result(result, (candidate_name, opponent_name))
            if result["winner"] != 0:
                print(f"Kandidātam jāuzvar abi mači pret {opponent_name}.", flush=True)
                return False

    return True


def load_model(name, folder):
    if name == "random":
        return None
    if re.fullmatch(r"(?:candidate_)?v[1-9]\d*", name) is None:
        raise ValueError("Norādi random, v1, v2 vai candidate_v1 u.tml.")
    return tf.keras.models.load_model(folder / (name + ".keras"), compile=False)


def save_model(model, path):
    temporary_path = path.with_name(path.stem + ".tmp.keras")
    model.save(temporary_path)
    temporary_path.replace(path)


def training_opponents(previous_name, previous_model, folder):
    if previous_name == "random":
        return [(None, "random", None)]

    opponents = [
        (previous_model, previous_name, None),
        (None, "Fire + Up", FIRE_UP_ACTION),
        (None, "random", None),
    ]
    older_versions = []
    for number in range(1, int(previous_name[1:])):
        name = f"v{number}"
        if (folder / f"{name}.keras").is_file():
            older_versions.append(name)

    if len(older_versions) > 2:
        rng = np.random.default_rng()
        older_versions = rng.choice(older_versions, size=2, replace=False).tolist()

    for name in older_versions:
        opponents.append((load_model(name, folder), name, None))
    return opponents


def train_version(matches=8, against="random", seed=24, folder=MODELS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if against == "random":
        version = "v1"
    elif re.fullmatch(r"v[1-9]\d*", against):
        version = f"v{int(against[1:]) + 1}"
    else:
        raise ValueError("Apmācībai norādi random vai saglabātu versiju v1, v2 u.tml.")

    version_path = folder / (version + ".keras")
    if version_path.exists():
        raise ValueError(
            f"{version} jau ir saglabāts. Nākamajai versijai trenē pret {version}."
        )

    candidate_name = "candidate_" + version
    candidate_path = folder / (candidate_name + ".keras")
    tf.keras.utils.set_random_seed(seed)
    opponent = load_model(against, folder)
    reference_model = opponent
    if opponent is not None and against != "v1":
        reference_model = load_model("v1", folder)
    if candidate_path.exists():
        model = load_model(candidate_name, folder)
    elif opponent is not None:
        model = tf.keras.models.clone_model(opponent)
        model.set_weights(opponent.get_weights())
    else:
        model = create_model()

    trainer = Trainer(model, seed, candidate_path.exists() or opponent is not None)
    names = (candidate_name, against)
    opponents = training_opponents(against, opponent, folder)
    opponent_names = ", ".join(name for _, name, _ in opponents)
    print(f"Atari apmācība, {candidate_name} pret {opponent_names}, {matches} mači.", flush=True)
    completed = 0
    try:
        for index in range(matches):
            opponent_index = index % len(opponents)
            match_opponent, opponent_name, fixed_action = opponents[opponent_index]
            round_number = index // len(opponents)
            first_on_left = round_number % 2 == 1
            result = play_match(
                (model, match_opponent), seed + 10 * index, first_on_left,
                trainer, fixed_action=fixed_action,
            )
            if result["winner"] is not None:
                completed += 1
            print(
                f"Mačs {index + 1}/{matches}, izvēles {trainer.decisions}, atjauninājumi {trainer.updates}.",
                flush=True,
            )
            print_result(result, (candidate_name, opponent_name))
            save_model(model, candidate_path)
    except KeyboardInterrupt:
        save_model(model, candidate_path)
        print(f"Apmācība apturēta. Saglabāts {candidate_path}.", flush=True)
        return candidate_path

    print(
        f"Pabeigti {completed}/{matches} apmācības mači. Saglabāts {candidate_path}.",
        flush=True,
    )
    if trainer.updates:
        if against == "random":
            passed = check_models((model, opponent), names, seed + 1_000_000)
        else:
            passed = check_benchmark((model, opponent), names, reference_model)
            if passed:
                passed = check_older_versions((model, opponent), names, folder)
        if passed:
            save_model(model, version_path)
            print(f"Saglabāta jaunā versija {version_path}.", flush=True)
            return version_path

    print("Kandidātu var trenēt tālāk ar to pašu komandu.", flush=True)
    return candidate_path


def show_match(first, second, seed=42, gif=None, folder=MODELS, swap=False):
    if gif is not None and Path(gif).exists():
        raise FileExistsError(f"{gif} jau pastāv. Izvēlies jaunu GIF nosaukumu.")
    models = (load_model(first, Path(folder)), load_model(second, Path(folder)))
    names = (first, second)
    result = play_match(models, seed, swap, gif=gif, names=names)
    print_result(result, names)
    if gif is not None:
        print(f"Mača ieraksts: {gif}", flush=True)
    return result
