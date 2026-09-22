import random

from src.core import SimulationCore
from src.utils.controllers.dummy_agent_policy import (
    action_decision,
    reset_episode
)


N_EPISODES = 50
MAX_TIME = 3000


scores = []


print("=" * 60)
print("RULE-BASED SURVIVAL CONTROLLER")
print("=" * 60)


for episode in range(
    1,
    N_EPISODES + 1
):

    seed = episode

    print()
    print("=" * 60)
    print(
        f"Episode {episode}/{N_EPISODES}"
    )
    print(
        f"Seed: {seed}"
    )
    print("=" * 60)

    reset_episode()

    env = SimulationCore(
        seed=seed
    )

    rng = random.Random(
        seed + 1000000
    )

    response = None

    # --------------------------------------------------------
    # Initial observations
    #
    # We can directly construct the first observations using
    # Creature.observe() correctly by supplying the actual
    # environment lists.
    # --------------------------------------------------------

    actions = []

    for agent in env.env.agents:

        observations = agent.observe(
            agents=env.env.agents,
            fruits=env.env.fruits,
            trees=env.env.trees,
            obstacles=env.env.obstacles,
            edges=env.env.edges,
            predators=env.env.predators
        )

        # Construct a temporary ObservationResponse.
        from src.utils.DTOs import ObservationResponse

        obs = ObservationResponse(
            agent_id=agent.id,
            energy=agent.energy,
            biome=env.env.get_biome(
                agent.x,
                agent.y
            ),
            age=agent.age,
            speed=agent.speed,
            sprint_speed=agent.sprint_speed,
            hearing_radius=agent.hearing_radius,
            vision_angle=agent.cone_angle,
            vision_range=agent.vision_radius,
            max_energy=agent.max_energy,
            observations=observations
        )

        actions.append(
            action_decision(
                obs,
                rng=rng
            )
        )

    response = env.step(actions)

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------

    while (
        response.game_status == "running"
        and response.sim_time < MAX_TIME
        and response.n_agents > 0
    ):

        actions = []

        for observation in response.agent_status:

            actions.append(
                action_decision(
                    observation,
                    rng=rng
                )
            )

        response = env.step(
            actions
        )

    score = float(
        response.score
    )

    scores.append(
        score
    )

    print(
        f"Score:          {score:.2f}"
    )

    print(
        f"Survival time:  "
        f"{response.sim_time:.1f}"
    )

    print(
        f"Agents remaining: "
        f"{response.n_agents}"
    )

    print(
        f"Mean score:     "
        f"{sum(scores) / len(scores):.2f}"
    )


print()
print("=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(
    f"Mean:   {sum(scores) / len(scores):.2f}"
)

print(
    f"Best:   {max(scores):.2f}"
)

print(
    f"Worst:  {min(scores):.2f}"
)

print("=" * 60)