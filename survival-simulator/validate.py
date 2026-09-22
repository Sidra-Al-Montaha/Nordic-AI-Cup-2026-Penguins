# ```python
import random
import numpy as np

from src.core import SimulationCore

from src.utils.controllers.dummy_agent_policy import (
    action_decision,
    load_q_table,
    agent_memory,
)


# ============================================================
# VALIDATION SET
# ============================================================

VALIDATION_SEEDS = range(
    101,
    121
)

MAX_TIME = 3000


# ============================================================
# LOAD TRAINED POLICY
# ============================================================

load_q_table()

print(
    f"Loaded Q-table with "
    f"{len(__import__('src.utils.controllers.dummy_agent_policy',
                     fromlist=['q_table']).q_table)} states."
)


# ============================================================
# RESULTS
# ============================================================

scores = []


# ============================================================
# VALIDATE
# ============================================================

for episode, seed in enumerate(
    VALIDATION_SEEDS,
    start=1
):

    print()
    print(
        f"Validation {episode}/"
        f"{len(VALIDATION_SEEDS)}"
    )

    print(
        f"Seed: {seed}"
    )


    sim = SimulationCore(
        seed=seed
    )

    action_rng = random.Random(
        seed + 2000000
    )

    agent_memory.clear()

    actions = []


    while True:

        state = sim.step(
            actions
        )

        actions = []


        for agent, agent_state in zip(
            sim.env.agents,
            state["observations"]
        ):

            action = action_decision(
                agent_state,
                action_rng,
                training=False,
                epsilon=0.0
            )

            actions.append(
                (
                    agent.agent_id,
                    action
                )
            )


        if state["num_agents"] == 0:

            break

        if sim.env.time >= MAX_TIME:

            break


    score = state["score"]

    scores.append(
        score
    )


    print(
        f"Score: {score:.2f}"
    )

    print(
        f"Time: {sim.env.time:.2f}"
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)

print(
    f"Mean score: "
    f"{np.mean(scores):.2f}"
)

print(
    f"Median score: "
    f"{np.median(scores):.2f}"
)

print(
    f"Best score: "
    f"{np.max(scores):.2f}"
)

print(
    f"Worst score: "
    f"{np.min(scores):.2f}"
)
# ```
