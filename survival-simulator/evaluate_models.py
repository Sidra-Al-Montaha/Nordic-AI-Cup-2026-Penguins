# evaluate_models.py

import random
import statistics

from src.core import SimulationCore

# Import your models here
# from src.utils.controllers import dummy_agent_policy
from src.utils.controllers import model_1
from src.utils.controllers import model_2
from src.utils.controllers import model_3
# from src.utils.controllers import model_4
# from src.utils.controllers import model_5
# from src.utils.controllers import q_learning


# ============================================================
# SETTINGS
# ============================================================

SEEDS = [1, 2, 3, 4, 5]

MODELS = {
    "model 1": model_1.action_decision,
    "model 2": model_2.action_decision,
    "model 3": model_3.action_decision,
    # "model 4": model_1.action_decision,
    # "model 5": model_1.action_decision,
}

# MODELS = {
#     "rule_based": dummy_agent_policy.action_decision,
#     # "model_2": model_2.action_decision,
#     # "model_3": model_3.action_decision,
#     # "q_learning": q_learning.action_decision,
# }


# ============================================================
# RUN ONE SIMULATION
# ============================================================

def run_simulation(action_decision, seed):
    sim = SimulationCore(seed=seed)

    action_rng = random.Random(seed)

    actions = []

    while True:
        state = sim.step(actions)

        actions = []

        for agent, agent_state in zip(sim.env.agents, state["observations"]):
            action = action_decision(agent_state, action_rng)
            actions.append((agent.agent_id, action))

        if state["num_agents"] == 0 or sim.env.time > 3000:
            return state["score"]


# ============================================================
# EVALUATE ALL MODELS
# ============================================================

def main():

    results = {}

    print("=" * 70)
    print("SURVIVAL SIMULATOR MODEL EVALUATION")
    print("=" * 70)

    print(f"Seeds: {SEEDS}")
    print()

    for model_name, policy in MODELS.items():

        print("-" * 70)
        print(f"Evaluating: {model_name}")
        print("-" * 70)

        scores = []

        for seed in SEEDS:

            score = run_simulation(policy, seed)
            scores.append(score)

            print(f"Seed {seed}: {score:.2f}")

        mean_score = statistics.mean(scores)
        median_score = statistics.median(scores)
        min_score = min(scores)
        max_score = max(scores)

        results[model_name] = {
            "scores": scores,
            "mean": mean_score,
            "median": median_score,
            "min": min_score,
            "max": max_score,
        }

        print()
        print(f"Mean:   {mean_score:.2f}")
        print(f"Median: {median_score:.2f}")
        print(f"Min:    {min_score:.2f}")
        print(f"Max:    {max_score:.2f}")
        print()

    # ========================================================
    # FINAL TABLE
    # ========================================================

    print()
    print("=" * 90)
    print("FINAL RESULTS")
    print("=" * 90)

    print(
        f"{'Model':<25}"
        f"{'Mean':>12}"
        f"{'Median':>12}"
        f"{'Min':>12}"
        f"{'Max':>12}"
    )

    print("-" * 90)

    # Sort by mean score
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1]["mean"],
        reverse=True
    )

    for model_name, result in sorted_results:

        print(
            f"{model_name:<25}"
            f"{result['mean']:>12.2f}"
            f"{result['median']:>12.2f}"
            f"{result['min']:>12.2f}"
            f"{result['max']:>12.2f}"
        )

    print("=" * 90)


if __name__ == "__main__":
    main()