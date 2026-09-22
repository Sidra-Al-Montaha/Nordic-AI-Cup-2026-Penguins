import random
import statistics
import sys

from src.core import SimulationCore

from src.utils.controllers import model_1
from src.utils.controllers import model_2
from src.utils.controllers import model_3


# ============================================================
# SETTINGS
# ============================================================

SEEDS = [6, 7, 8, 9, 10]

MODELS = {
    "model1": model_1.action_decision,
    "model2": model_2.action_decision,
    "model3": model_3.action_decision,
}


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

        for agent, agent_state in zip(
            sim.env.agents,
            state["observations"]
        ):
            action = action_decision(agent_state, action_rng)
            actions.append((agent.agent_id, action))

        if state["num_agents"] == 0 or sim.env.time > 3000:
            return state["score"]


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(model_name):

    policy = MODELS[model_name]

    print("=" * 70)
    print(f"Evaluating: {model_name}")
    print("=" * 70)

    print(f"Seeds: {SEEDS}")
    print()

    scores = []

    for seed in SEEDS:

        score = run_simulation(policy, seed)

        scores.append(score)

        print(
            f"Seed {seed}: {score:.2f}",
            flush=True
        )

    print()
    print(f"Mean:   {statistics.mean(scores):.2f}")
    print(f"Median: {statistics.median(scores):.2f}")
    print(f"Min:    {min(scores):.2f}")
    print(f"Max:    {max(scores):.2f}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:

        print("Usage:")
        print("  python evaluate_models.py model1")
        print("  python evaluate_models.py model2")
        print("  python evaluate_models.py model3")
        print()

        print("Available models:")
        for model_name in MODELS:
            print(f"  {model_name}")

        sys.exit(1)

    model_name = sys.argv[1]

    if model_name not in MODELS:

        print(f"Unknown model: {model_name}")
        print()

        print("Available models:")
        for name in MODELS:
            print(f"  {name}")

        sys.exit(1)

    evaluate_model(model_name)