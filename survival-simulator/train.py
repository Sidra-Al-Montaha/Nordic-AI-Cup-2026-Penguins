# train.py

import math
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.core import SimulationCore
from src.utils.DTOs import ActionRequest


# ============================================================
# SETTINGS
# ============================================================

N_ENVS = 4
ROLLOUT_STEPS = 128
NUM_UPDATES = 150

GAMMA = 0.995
GAE_LAMBDA = 0.95

LEARNING_RATE = 1.5e-4
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.02

PPO_EPOCHS = 3
BATCH_SIZE = 512

DEVICE = torch.device("cpu")

EVAL_EVERY = 10

EVAL_SEEDS = [
    10001, 10002, 10003, 10004,
    10005, 10006, 10007, 10008
]

MODEL_PATH = "ppo_survival_best.pt"


# ============================================================
# ACTION SPACE
# ============================================================

# We remove some redundant actions.
#
# The agent can:
#   stand still
#   walk straight
#   move faster straight
#   sprint straight
#   turn left/right while moving
#   turn sharply left/right while moving
#
# Each useful action also has a spawn version.

BASE_ACTIONS = [
    # distance, direction, turn
    (0.0,  0.0,  0.0),

    (5.0,  0.0,  0.0),
    (10.0, 0.0,  0.0),
    (20.0, 0.0,  0.0),

    (10.0, 0.0,  math.pi / 4),
    (10.0, 0.0, -math.pi / 4),

    (10.0, 0.0,  math.pi / 2),
    (10.0, 0.0, -math.pi / 2),
]

ACTIONS = []

for distance, direction, turn in BASE_ACTIONS:

    # Normal action.
    ACTIONS.append(
        (distance, direction, turn, False)
    )

    # Same movement, but attempt reproduction.
    #
    # We do not create spawn variants for standing still.
    if distance > 0:
        ACTIONS.append(
            (distance, direction, turn, True)
        )

N_ACTIONS = len(ACTIONS)


# ============================================================
# STATE
# ============================================================

BIOMES = [
    "forest",
    "grassland",
    "swamp",
    "desert",
    "river",
]

OBJECT_TYPES = [
    "Fruit",
    "Agent",
    "Predator",
    "Tree",
]


def encode_observation(
    obs,
    previous_energy=0.0,
    previous_action=0
):

    state = []

    energy = float(obs["energy"])
    max_energy = max(
        float(obs["max_energy"]),
        1.0
    )

    # --------------------------------------------------------
    # Agent information
    # --------------------------------------------------------

    state.append(energy / max_energy)
    state.append(float(obs["age"]) / 100.0)
    state.append(float(obs["speed"]) / 20.0)
    state.append(float(obs["sprint_speed"]) / 20.0)
    state.append(float(obs["hearing_radius"]) / 100.0)
    state.append(float(obs["vision_range"]) / 300.0)

    # --------------------------------------------------------
    # Energy trend
    # --------------------------------------------------------

    energy_change = (
        energy - previous_energy
    ) / max_energy

    state.append(
        float(
            np.clip(
                energy_change,
                -1.0,
                1.0
            )
        )
    )

    # --------------------------------------------------------
    # Biome
    # --------------------------------------------------------

    biome = obs["biome"]

    for b in BIOMES:
        state.append(
            1.0 if biome == b else 0.0
        )

    # --------------------------------------------------------
    # Objects
    # --------------------------------------------------------

    observations = obs.get(
        "observations",
        []
    )

    for object_type in OBJECT_TYPES:

        objects = [
            x for x in observations
            if x.get("type") == object_type
        ]

        objects.sort(
            key=lambda x:
            float(
                x.get(
                    "distance",
                    999999
                )
            )
        )

        for i in range(3):

            if i < len(objects):

                obj = objects[i]

                distance = float(
                    obj.get(
                        "distance",
                        999999
                    )
                )

                angle = float(
                    obj.get(
                        "angle",
                        0.0
                    )
                )

                state.append(
                    np.clip(
                        distance / 300.0,
                        0.0,
                        2.0
                    )
                )

                state.append(
                    angle / math.pi
                )

            else:

                state.append(1.0)
                state.append(0.0)

        state.append(
            min(
                len(objects),
                10
            ) / 10.0
        )

    # --------------------------------------------------------
    # Edges
    # --------------------------------------------------------

    edges = [
        x for x in observations
        if x.get("type") == "Edge"
    ]

    edge_features = []

    for edge in edges[:3]:

        coords = edge.get("coords")

        if coords is None:
            continue

        try:

            (x1, y1), (x2, y2) = coords

            d1 = math.sqrt(
                x1 * x1 +
                y1 * y1
            )

            d2 = math.sqrt(
                x2 * x2 +
                y2 * y2
            )

            a1 = math.atan2(
                y1,
                x1
            )

            edge_features.extend([
                np.clip(
                    d1 / 300.0,
                    0.0,
                    2.0
                ),
                a1 / math.pi,
                np.clip(
                    d2 / 300.0,
                    0.0,
                    2.0
                )
            ])

        except Exception:
            pass

    while len(edge_features) < 9:
        edge_features.append(1.0)

    state.extend(
        edge_features[:9]
    )

    # --------------------------------------------------------
    # Previous action
    # --------------------------------------------------------

    state.append(
        2.0 *
        previous_action /
        max(N_ACTIONS - 1, 1)
        - 1.0
    )

    return np.asarray(
        state,
        dtype=np.float32
    )


STATE_SIZE = 50


# ============================================================
# NETWORK
# ============================================================

class ActorCritic(nn.Module):

    def __init__(
        self,
        state_size,
        n_actions
    ):

        super().__init__()

        self.shared = nn.Sequential(

            nn.Linear(
                state_size,
                256
            ),

            nn.Tanh(),

            nn.Linear(
                256,
                256
            ),

            nn.Tanh()
        )

        self.actor = nn.Sequential(

            nn.Linear(
                256,
                128
            ),

            nn.Tanh(),

            nn.Linear(
                128,
                n_actions
            )
        )

        self.critic = nn.Sequential(

            nn.Linear(
                256,
                128
            ),

            nn.Tanh(),

            nn.Linear(
                128,
                1
            )
        )

    def forward(self, x):

        features = self.shared(x)

        logits = self.actor(
            features
        )

        values = self.critic(
            features
        ).squeeze(-1)

        return logits, values

    def act(self, x):

        logits, values = self.forward(x)

        distribution = torch.distributions.Categorical(
            logits=logits
        )

        actions = distribution.sample()

        log_probs = distribution.log_prob(
            actions
        )

        return (
            actions,
            log_probs,
            values
        )

    def evaluate_actions(
        self,
        x,
        actions
    ):

        logits, values = self.forward(x)

        distribution = torch.distributions.Categorical(
            logits=logits
        )

        log_probs = distribution.log_prob(
            actions
        )

        entropy = distribution.entropy()

        return (
            log_probs,
            entropy,
            values
        )


# ============================================================
# ENVIRONMENT
# ============================================================

def make_environment(seed):

    return SimulationCore(

        env_width=1600,
        env_height=1200,

        chunk_size=400,

        starting_agents=5,

        starting_predators=0,

        starting_fruits=1600 // 50,

        starting_trees=50,

        seed=seed,

        dt=1 / 10
    )


# ============================================================
# ACTION
# ============================================================

def make_action(
    agent_id,
    action_index
):

    (
        move_distance,
        move_direction,
        turn_angle,
        spawn
    ) = ACTIONS[action_index]

    return (
        agent_id,

        ActionRequest(
            agent_id=agent_id,

            move_distance=move_distance,

            move_direction=move_direction,

            turn_angle=turn_angle,

            spawn_agent=spawn
        )
    )


# ============================================================
# REWARD
# ============================================================

def calculate_reward(
    old_obs,
    new_obs,
    old_num_agents,
    new_num_agents
):

    reward = 0.10

    old_energy = float(
        old_obs["energy"]
    )

    new_energy = float(
        new_obs["energy"]
    )

    energy_difference = (
        new_energy -
        old_energy
    )

    # Food / energy gain.
    if energy_difference > 0:

        reward += min(
            energy_difference * 0.025,
            1.5
        )

    # Mild penalty for energy loss.
    elif energy_difference < 0:

        reward += max(
            energy_difference * 0.005,
            -0.15
        )

    # Successful reproduction.
    if new_num_agents > old_num_agents:

        reward += 0.5

    # Agent death.
    if new_num_agents < old_num_agents:

        reward -= 2.0

    return reward


# ============================================================
# GAE
# ============================================================

def compute_gae(
    rewards,
    values,
    next_values,
    dones
):

    advantages = np.zeros_like(
        rewards
    )

    gae = 0.0

    for t in reversed(
        range(len(rewards))
    ):

        if dones[t]:

            delta = (
                rewards[t]
                - values[t]
            )

            gae = delta

        else:

            delta = (
                rewards[t]
                + GAMMA *
                next_values[t]
                - values[t]
            )

            gae = (
                delta
                + GAMMA
                * GAE_LAMBDA
                * gae
            )

        advantages[t] = gae

    returns = (
        advantages +
        values
    )

    return (
        advantages,
        returns
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    seeds
):

    model.eval()

    scores = []

    for seed in seeds:

        env = make_environment(
            seed
        )

        previous_energy = \
            defaultdict(float)

        previous_action = \
            defaultdict(int)

        while env.env.agents:

            agents = list(
                env.env.agents
            )

            if not agents:
                break

            states = []
            agent_ids = []

            for agent in agents:

                obs = env.env.get_agent_state(
                    agent.agent_id
                )

                state = encode_observation(

                    obs,

                    previous_energy.get(
                        agent.agent_id,
                        obs["energy"]
                    ),

                    previous_action.get(
                        agent.agent_id,
                        0
                    )
                )

                states.append(state)

                agent_ids.append(
                    agent.agent_id
                )

            state_tensor = torch.tensor(
                np.asarray(states),
                dtype=torch.float32,
                device=DEVICE
            )

            logits, _ = model(
                state_tensor
            )

            action_indices = torch.argmax(
                logits,
                dim=1
            ).cpu().numpy()

            actions = []

            for i, agent_id in enumerate(
                agent_ids
            ):

                action_index = int(
                    action_indices[i]
                )

                actions.append(
                    make_action(
                        agent_id,
                        action_index
                    )
                )

                previous_energy[agent_id] = \
                    env.env.get_agent_state(
                        agent_id
                    )["energy"]

                previous_action[agent_id] = \
                    action_index

            if not actions:
                break

            state = env.step(
                actions
            )

            if (
                state["num_agents"] == 0
                or state["sim_time"] > 3000
            ):
                break

        scores.append(
            float(state["score"])
        )

    model.train()

    return scores


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "State size:",
        STATE_SIZE
    )

    print(
        "Number of actions:",
        N_ACTIONS
    )

    print(
        "Using:",
        DEVICE
    )

    print(
        "Environments:",
        N_ENVS
    )

    print(
        "Rollout steps:",
        ROLLOUT_STEPS
    )

    model = ActorCritic(
        STATE_SIZE,
        N_ACTIONS
    ).to(DEVICE)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    environments = [
        make_environment(
            1000 + i
        )
        for i in range(N_ENVS)
    ]

    previous_energy = [
        defaultdict(float)
        for _ in range(N_ENVS)
    ]

    previous_action = [
        defaultdict(int)
        for _ in range(N_ENVS)
    ]

    best_eval = -float("inf")

    total_transitions = 0

    # ========================================================
    # TRAINING
    # ========================================================

    for update in range(
        1,
        NUM_UPDATES + 1
    ):

        states = []
        actions = []
        old_log_probs = []

        rewards = []
        values = []
        dones = []

        next_states = []

        episode_scores = []

        # ----------------------------------------------------
        # Rollout
        # ----------------------------------------------------

        for env_index in range(
            N_ENVS
        ):

            env = environments[
                env_index
            ]

            # Reset finished environments.
            if (
                len(env.env.agents) == 0
                or env.env.time > 3000
            ):

                if env.env.time > 0:

                    episode_scores.append(
                        float(
                            env.env.score
                        )
                    )

                seed = (
                    1000
                    + env_index
                    + update * 100
                )

                environments[
                    env_index
                ] = make_environment(
                    seed
                )

                env = environments[
                    env_index
                ]

                previous_energy[
                    env_index
                ].clear()

                previous_action[
                    env_index
                ].clear()

            # ------------------------------------------------
            # Limit how much one environment contributes.
            # ------------------------------------------------

            for step in range(
                ROLLOUT_STEPS
            ):

                agents = list(
                    env.env.agents
                )

                if not agents:

                    episode_scores.append(
                        float(
                            env.env.score
                        )
                    )

                    break

                # --------------------------------------------
                # Current states
                # --------------------------------------------

                current_states = []
                agent_ids = []
                old_observations = {}

                for agent in agents:

                    obs = env.env.get_agent_state(
                        agent.agent_id
                    )

                    old_observations[
                        agent.agent_id
                    ] = obs

                    encoded = encode_observation(

                        obs,

                        previous_energy[
                            env_index
                        ].get(
                            agent.agent_id,
                            obs["energy"]
                        ),

                        previous_action[
                            env_index
                        ].get(
                            agent.agent_id,
                            0
                        )
                    )

                    current_states.append(
                        encoded
                    )

                    agent_ids.append(
                        agent.agent_id
                    )

                state_tensor = torch.tensor(

                    np.asarray(
                        current_states
                    ),

                    dtype=torch.float32,

                    device=DEVICE
                )

                # --------------------------------------------
                # ONE network call
                # --------------------------------------------

                with torch.no_grad():

                    sampled_actions, \
                    log_probs, \
                    state_values = \
                        model.act(
                            state_tensor
                        )

                sampled_actions = \
                    sampled_actions.cpu().numpy()

                log_probs = \
                    log_probs.cpu().numpy()

                state_values = \
                    state_values.cpu().numpy()

                # --------------------------------------------
                # Environment actions
                # --------------------------------------------

                env_actions = []

                for i, agent_id in enumerate(
                    agent_ids
                ):

                    action_index = int(
                        sampled_actions[i]
                    )

                    env_actions.append(
                        make_action(
                            agent_id,
                            action_index
                        )
                    )

                    previous_action[
                        env_index
                    ][agent_id] = \
                        action_index

                old_num_agents = len(
                    env.env.agents
                )

                # --------------------------------------------
                # Step
                # --------------------------------------------

                env.step(
                    env_actions
                )

                new_num_agents = len(
                    env.env.agents
                )

                new_observations = {

                    agent.agent_id:
                    env.env.get_agent_state(
                        agent.agent_id
                    )

                    for agent in env.env.agents
                }

                # --------------------------------------------
                # Store transitions
                # --------------------------------------------

                for i, agent_id in enumerate(
                    agent_ids
                ):

                    old_obs = \
                        old_observations[
                            agent_id
                        ]

                    new_obs = \
                        new_observations.get(
                            agent_id
                        )

                    if new_obs is None:

                        reward = -1.90

                        done = True

                        next_state = np.zeros(
                            STATE_SIZE,
                            dtype=np.float32
                        )

                    else:

                        reward = calculate_reward(

                            old_obs,

                            new_obs,

                            old_num_agents,

                            new_num_agents
                        )

                        done = False

                        next_state = encode_observation(

                            new_obs,

                            old_obs["energy"],

                            int(
                                sampled_actions[i]
                            )
                        )

                        previous_energy[
                            env_index
                        ][agent_id] = \
                            new_obs["energy"]

                    states.append(
                        current_states[i]
                    )

                    actions.append(
                        int(
                            sampled_actions[i]
                        )
                    )

                    old_log_probs.append(
                        float(
                            log_probs[i]
                        )
                    )

                    rewards.append(
                        float(reward)
                    )

                    values.append(
                        float(
                            state_values[i]
                        )
                    )

                    dones.append(
                        done
                    )

                    next_states.append(
                        next_state
                    )

                # --------------------------------------------
                # Episode finished
                # --------------------------------------------

                if (
                    len(env.env.agents) == 0
                    or env.env.time > 3000
                ):

                    episode_scores.append(
                        float(
                            env.env.score
                        )
                    )

                    break

        # ====================================================
        # BATCHED NEXT VALUES
        # ====================================================

        if not states:
            continue

        with torch.no_grad():

            next_tensor = torch.tensor(

                np.asarray(
                    next_states
                ),

                dtype=torch.float32,

                device=DEVICE
            )

            _, next_value_tensor = \
                model(
                    next_tensor
                )

            next_values = \
                next_value_tensor.cpu().numpy()

        next_values[
            np.asarray(
                dones,
                dtype=bool
            )
        ] = 0.0

        # ====================================================
        # GAE
        # ====================================================

        rewards_np = np.asarray(
            rewards,
            dtype=np.float32
        )

        values_np = np.asarray(
            values,
            dtype=np.float32
        )

        dones_np = np.asarray(
            dones,
            dtype=bool
        )

        advantages, returns = \
            compute_gae(

                rewards_np,

                values_np,

                next_values,

                dones_np
            )

        # ====================================================
        # NORMALISE ADVANTAGES
        # ====================================================

        advantages = (

            advantages -
            advantages.mean()

        ) / (

            advantages.std() +
            1e-8
        )

        # ====================================================
        # TENSORS
        # ====================================================

        states_tensor = torch.tensor(

            np.asarray(states),

            dtype=torch.float32,

            device=DEVICE
        )

        actions_tensor = torch.tensor(

            np.asarray(actions),

            dtype=torch.long,

            device=DEVICE
        )

        old_log_probs_tensor = torch.tensor(

            np.asarray(old_log_probs),

            dtype=torch.float32,

            device=DEVICE
        )

        advantages_tensor = torch.tensor(

            advantages,

            dtype=torch.float32,

            device=DEVICE
        )

        returns_tensor = torch.tensor(

            returns,

            dtype=torch.float32,

            device=DEVICE
        )

        # ====================================================
        # PPO UPDATE
        # ====================================================

        n_samples = len(
            states
        )

        indices = np.arange(
            n_samples
        )

        total_loss = 0.0
        total_actor = 0.0
        total_value = 0.0
        total_entropy = 0.0

        n_batches = 0

        for epoch in range(
            PPO_EPOCHS
        ):

            np.random.shuffle(
                indices
            )

            for start in range(
                0,
                n_samples,
                BATCH_SIZE
            ):

                batch_indices = indices[
                    start:
                    start + BATCH_SIZE
                ]

                batch_indices = torch.tensor(

                    batch_indices,

                    dtype=torch.long,

                    device=DEVICE
                )

                batch_states = \
                    states_tensor[
                        batch_indices
                    ]

                batch_actions = \
                    actions_tensor[
                        batch_indices
                    ]

                batch_old_log_probs = \
                    old_log_probs_tensor[
                        batch_indices
                    ]

                batch_advantages = \
                    advantages_tensor[
                        batch_indices
                    ]

                batch_returns = \
                    returns_tensor[
                        batch_indices
                    ]

                new_log_probs, \
                entropy, \
                new_values = \
                    model.evaluate_actions(

                        batch_states,

                        batch_actions
                    )

                ratio = torch.exp(

                    new_log_probs -
                    batch_old_log_probs
                )

                unclipped = (
                    ratio *
                    batch_advantages
                )

                clipped = (

                    torch.clamp(
                        ratio,
                        1.0 - CLIP_EPS,
                        1.0 + CLIP_EPS
                    )
                    *
                    batch_advantages
                )

                actor_loss = -torch.min(
                    unclipped,
                    clipped
                ).mean()

                value_loss = (

                    new_values -
                    batch_returns
                ).pow(2).mean()

                entropy_mean = \
                    entropy.mean()

                loss = (

                    actor_loss

                    + VALUE_COEF *
                    value_loss

                    - ENTROPY_COEF *
                    entropy_mean
                )

                optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    0.5
                )

                optimizer.step()

                total_loss += \
                    loss.item()

                total_actor += \
                    actor_loss.item()

                total_value += \
                    value_loss.item()

                total_entropy += \
                    entropy_mean.item()

                n_batches += 1

        # ====================================================
        # STATISTICS
        # ====================================================

        total_transitions += \
            n_samples

        mean_loss = \
            total_loss / max(
                n_batches,
                1
            )

        mean_actor = \
            total_actor / max(
                n_batches,
                1
            )

        mean_value = \
            total_value / max(
                n_batches,
                1
            )

        mean_entropy = \
            total_entropy / max(
                n_batches,
                1
            )

        if episode_scores:

            mean_score = np.mean(
                episode_scores
            )

            best_score = np.max(
                episode_scores
            )

            score_text = (

                f"Mean {mean_score:7.2f} | "
                f"Best {best_score:7.2f}"
            )

        else:

            score_text = (
                "Mean      -- | "
                "Best      --"
            )

        print(

            f"Update {update:3d} | "

            f"Transitions {n_samples:6d} | "

            f"Episodes {len(episode_scores):3d} | "

            f"{score_text} | "

            f"Total {total_transitions:8d} | "

            f"Loss {mean_loss:7.3f} | "

            f"Actor {mean_actor:7.3f} | "

            f"Value {mean_value:7.3f} | "

            f"Entropy {mean_entropy:6.3f}"
        )

        # ====================================================
        # EVALUATION
        # ====================================================

        if update % EVAL_EVERY == 0:

            eval_scores = evaluate(
                model,
                EVAL_SEEDS
            )

            eval_mean = np.mean(
                eval_scores
            )

            eval_median = np.median(
                eval_scores
            )

            eval_min = np.min(
                eval_scores
            )

            eval_max = np.max(
                eval_scores
            )

            print()
            print(
                "EVALUATION"
            )

            print(
                f"Mean   {eval_mean:.2f}"
            )

            print(
                f"Median {eval_median:.2f}"
            )

            print(
                f"Min    {eval_min:.2f}"
            )

            print(
                f"Max    {eval_max:.2f}"
            )

            print(
                "Scores",
                [
                    round(x, 1)
                    for x in eval_scores
                ]
            )

            if eval_mean > best_eval:

                best_eval = eval_mean

                torch.save(

                    {
                        "model_state_dict":
                            model.state_dict(),

                        "optimizer_state_dict":
                            optimizer.state_dict(),

                        "eval_mean":
                            best_eval,

                        "eval_scores":
                            eval_scores,

                        "update":
                            update
                    },

                    MODEL_PATH
                )

                print(
                    f"NEW BEST {best_eval:.2f}"
                )

            print()


if __name__ == "__main__":
    main()