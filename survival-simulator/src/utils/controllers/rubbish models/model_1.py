import random
import numpy as np

from src.utils.DTOs import ActionRequest


# ============================================================
# PARAMETERS
# ============================================================

# How long the agent keeps exploring in approximately the
# same direction when there is no fruit.
EXPLORATION_DURATION = 35

# How long an escape direction is maintained.
ESCAPE_DURATION = 15

# Predator direction is maintained for several steps so the
# agent does not jitter.
PREDATOR_DURATION = 6

# How many consecutive steps of nearly unchanged obstacle
# distance are considered "stuck".
STUCK_THRESHOLD = 3

# Very close obstacle.
OBSTACLE_DANGER_DISTANCE = 25

# Start making a mild correction before reaching the obstacle.
OBSTACLE_WARNING_DISTANCE = 45

# Reproduction threshold.
#
# Starting agents have 150 energy and reproduction costs 100,
# so do NOT reproduce immediately.
REPRODUCTION_THRESHOLD = 300

# Do not reproduce again for this many decisions.
REPRODUCTION_COOLDOWN = 100


# ============================================================
# RELATIVE MOVEMENT DIRECTIONS
# ============================================================
#
# These are relative to the agent's current orientation.
#
#       2
#       |
#   1   |   7
#       |
# 3 ----0---- 5
#       |
#   3?  | 
#
# More precisely:
#
# 0 = forward
# 1 = forward-left
# 2 = left
# 3 = backward-left
# 4 = backward
# 5 = backward-right
# 6 = right
# 7 = forward-right

ACTIONS = [
    0.0,
    np.pi / 4,
    np.pi / 2,
    3 * np.pi / 4,
    np.pi,
    -3 * np.pi / 4,
    -np.pi / 2,
    -np.pi / 4,
]


# ============================================================
# GLOBAL MEMORY
# ============================================================

agent_memory = {}


# ============================================================
# HELPERS
# ============================================================

def closest_object(objects):
    if not objects:
        return None

    return min(
        objects,
        key=lambda obj: obj["distance"]
    )


def angle_difference(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def action_closest_to_angle(angle):
    """
    Find the discrete movement action closest to an angle.
    """
    return min(
        range(len(ACTIONS)),
        key=lambda i: abs(
            angle_difference(ACTIONS[i], angle)
        )
    )


def closest_edge_info(edges):
    """
    Find the closest point of the closest visible edge.

    Edge coordinates are already relative to the agent.
    """

    if not edges:
        return None

    closest_distance = float("inf")
    closest_angle = 0.0
    closest_edge = None

    for edge in edges:

        (x1, y1), (x2, y2) = edge["coords"]

        dx = x2 - x1
        dy = y2 - y1

        length_squared = dx * dx + dy * dy

        if length_squared == 0:
            continue

        # Projection of the origin onto the line segment.
        t = -(x1 * dx + y1 * dy) / length_squared
        t = max(0.0, min(1.0, t))

        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        distance = np.hypot(
            closest_x,
            closest_y
        )

        if distance < closest_distance:

            closest_distance = distance

            closest_angle = np.arctan2(
                closest_y,
                closest_x
            )

            closest_edge = edge

    if closest_edge is None:
        return None

    return (
        closest_edge,
        closest_distance,
        closest_angle
    )


# ============================================================
# MEMORY
# ============================================================

def create_memory():

    return {

        # ----------------------------------------------------
        # General exploration
        # ----------------------------------------------------

        "exploration_action": 0,
        "exploration_timer": 0,

        # ----------------------------------------------------
        # Predator
        # ----------------------------------------------------

        "predator_action": 0,
        "predator_timer": 0,

        # ----------------------------------------------------
        # Escape
        # ----------------------------------------------------

        "escape_action": 0,
        "escape_timer": 0,

        # ----------------------------------------------------
        # Stuck detection
        # ----------------------------------------------------

        "obstacle_distances": [],

        "stuck_counter": 0,

        # ----------------------------------------------------
        # Reproduction
        # ----------------------------------------------------

        "reproduction_cooldown": 0,
    }


# ============================================================
# EXPLORATION
# ============================================================

def choose_exploration_action(rng):
    """
    Choose a smooth direction for travelling through a new
    region.

    We deliberately favour forward and gentle turns rather
    than constantly choosing sideways/backwards movement.
    """

    choices = [
        0,  # forward
        0,
        0,
        1,  # forward-left
        7,  # forward-right
        1,
        7,
        2,  # occasional stronger turn
        6,
    ]

    return rng.choice(choices)


# ============================================================
# STUCK DETECTION
# ============================================================

def update_stuck_state(memory, edges):

    info = closest_edge_info(edges)

    if info is None:

        memory["obstacle_distances"].clear()

        memory["stuck_counter"] = max(
            0,
            memory["stuck_counter"] - 1
        )

        return False

    _, distance, _ = info

    history = memory["obstacle_distances"]

    history.append(distance)

    # Keep only recent history.
    if len(history) > 10:
        history.pop(0)

    if len(history) < 7:
        return False

    # If the distance to the nearest obstacle barely changes,
    # the agent is probably repeatedly colliding with it.
    variation = max(history) - min(history)

    if variation < 6:

        memory["stuck_counter"] += 1

    else:

        memory["stuck_counter"] = max(
            0,
            memory["stuck_counter"] - 2
        )

    return (
        memory["stuck_counter"] >= STUCK_THRESHOLD
    )


# ============================================================
# OBSTACLE HANDLING
# ============================================================

def obstacle_adjustment(
    selected_action,
    edges,
    move_distance,
):
    """
    Only intervene when an obstacle is actually close.

    We do NOT follow walls.

    The purpose of this function is simply to prevent the
    normal controller from repeatedly driving directly into
    an obstacle.
    """

    info = closest_edge_info(edges)

    if info is None:
        return selected_action, move_distance

    _, distance, angle = info

    # --------------------------------------------------------
    # Very close obstacle
    # --------------------------------------------------------

    if distance < OBSTACLE_DANGER_DISTANCE:

        # If obstacle is approximately straight ahead,
        # choose a sideways direction.
        if abs(angle) < np.pi / 2:

            if angle >= 0:

                # Obstacle is above/left.
                selected_action = 6

            else:

                # Obstacle is below/right.
                selected_action = 2

            move_distance = min(
                move_distance,
                7.0
            )

    # --------------------------------------------------------
    # Warning distance
    # --------------------------------------------------------

    elif distance < OBSTACLE_WARNING_DISTANCE:

        # Only make a correction if the obstacle is actually
        # in front of us.
        if abs(angle) < np.pi / 3:

            if angle > 0:
                selected_action = 7
            else:
                selected_action = 1

            move_distance = min(
                move_distance,
                9.0
            )

    return selected_action, move_distance


# ============================================================
# MAIN POLICY
# ============================================================

def action_decision(
    observation_response: dict,
    rng: random.Random
):

    # ========================================================
    # READ OBSERVATION
    # ========================================================

    agent_id = observation_response["agent_id"]

    observations = observation_response["observations"]

    energy = observation_response["energy"]
    max_energy = observation_response["max_energy"]

    speed = observation_response["speed"]
    sprint_speed = observation_response["sprint_speed"]

    # ========================================================
    # INITIALISE MEMORY
    # ========================================================

    if agent_id not in agent_memory:

        agent_memory[agent_id] = create_memory()

    memory = agent_memory[agent_id]

    # ========================================================
    # CATEGORISE OBSERVATIONS
    # ========================================================

    fruits = []
    predators = []
    edges = []

    for obj in observations:

        if obj["type"] == "Fruit":

            fruits.append(obj)

        elif obj["type"] == "Predator":

            predators.append(obj)

        elif obj["type"] == "Edge":

            edges.append(obj)

    # ========================================================
    # COOLDOWNS
    # ========================================================

    if memory["reproduction_cooldown"] > 0:

        memory["reproduction_cooldown"] -= 1

    # ========================================================
    # STUCK DETECTION
    # ========================================================

    stuck = update_stuck_state(
        memory,
        edges
    )

    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    selected_action = 0
    move_distance = speed
    turn_angle = 0.0

    # ========================================================
    # 1. PREDATOR
    # ========================================================
    #
    # Only activate predator behaviour when the predator is
    # actually close enough to matter.
    #
    # This also fixes the NoneType crash from the previous
    # version: a distant predator no longer enters a branch
    # that leaves selected_action undefined.

    close_predator = None

    if predators:

        closest_predator = closest_object(
            predators
        )

        if closest_predator["distance"] < 120:

            close_predator = closest_predator

    if close_predator is not None:

        predator = close_predator

        # Direction directly away from predator.
        away_angle = (
            predator["angle"] + np.pi
        )

        desired_action = action_closest_to_angle(
            away_angle
        )

        # ----------------------------------------------------
        # Keep escape direction for several steps.
        # ----------------------------------------------------

        if memory["predator_timer"] <= 0:

            memory["predator_action"] = (
                desired_action
            )

            memory["predator_timer"] = (
                PREDATOR_DURATION
            )

        selected_action = (
            memory["predator_action"]
        )

        memory["predator_timer"] -= 1

        # Sprint only if we have enough energy.
        if energy > max_energy * 0.25:

            move_distance = sprint_speed

        else:

            move_distance = speed

        # Rotate towards the escape direction.
        turn_angle = np.clip(
            ACTIONS[selected_action],
            -np.pi / 3,
            np.pi / 3
        )

    # ========================================================
    # 2. ESCAPE FROM OBSTACLE
    # ========================================================

    elif stuck:

        # Start a new escape manoeuvre.
        if memory["escape_timer"] <= 0:

            # Mostly sideways movement.
            #
            # We avoid choosing exactly forward because
            # forward is likely the direction that caused
            # the problem.
            escape_choices = [
                2,
                6,
                2,
                6,
                1,
                7,
                3,
                5,
            ]

            memory["escape_action"] = rng.choice(
                escape_choices
            )

            memory["escape_timer"] = (
                ESCAPE_DURATION
            )

        selected_action = (
            memory["escape_action"]
        )

        memory["escape_timer"] -= 1

        move_distance = speed

        # Actually turn the agent so that the new direction
        # becomes its new heading.
        turn_angle = np.clip(
            ACTIONS[selected_action],
            -np.pi / 2,
            np.pi / 2
        )

    # ========================================================
    # 3. FRUIT
    # ========================================================

    elif fruits:

        fruit = closest_object(fruits)

        fruit_angle = fruit["angle"]

        selected_action = action_closest_to_angle(
            fruit_angle
        )

        # Fruit is the main reason to spend energy moving
        # purposefully.
        move_distance = speed

        # If fruit is very close, don't overreact.
        if fruit["distance"] < 30:

            move_distance = min(
                speed,
                fruit["distance"]
            )

        # Turn towards the fruit smoothly.
        turn_angle = np.clip(
            fruit_angle * 0.5,
            -np.pi / 6,
            np.pi / 6
        )

        # A fruit has been found, so reset exploration.
        memory["exploration_timer"] = 0

    # ========================================================
    # 4. EXPLORATION
    # ========================================================
    #
    # This is the important new behaviour.
    #
    # If there is no fruit in the current visible/hearing
    # region, the agent should not simply wander locally.
    #
    # It commits to travelling in one direction for a while,
    # allowing it to enter a different part of the map.

    else:

        if memory["exploration_timer"] <= 0:

            memory["exploration_action"] = (
                choose_exploration_action(rng)
            )

            memory["exploration_timer"] = (
                EXPLORATION_DURATION
            )

        selected_action = (
            memory["exploration_action"]
        )

        memory["exploration_timer"] -= 1

        move_distance = speed

        # Gentle permanent rotation when beginning a new
        # exploration direction.
        if memory["exploration_timer"] == (
            EXPLORATION_DURATION - 1
        ):

            turn_angle = np.clip(
                ACTIONS[selected_action] * 0.6,
                -np.pi / 4,
                np.pi / 4
            )

    # ========================================================
    # 5. OBSTACLE SAFETY
    # ========================================================

    # Don't let ordinary exploration/fruit movement drive
    # directly into an obstacle.
    #
    # Do not override a predator escape or stuck escape.
    if (
        close_predator is None
        and not stuck
    ):

        selected_action, move_distance = (
            obstacle_adjustment(
                selected_action,
                edges,
                move_distance
            )
        )

    # ========================================================
    # LOW ENERGY
    # ========================================================

    if energy < max_energy * 0.20:

        # Never sprint when nearly empty.
        move_distance = speed

    # ========================================================
    # REPRODUCTION
    # ========================================================
    #
    # Starting energy = 150.
    #
    # Reproduction costs 100, so reproducing immediately would
    # leave the parent with only about 50 energy.
    #
    # We therefore wait until the agent has a substantial
    # reserve.
    #
    # We also avoid reproducing while running from a predator
    # or while stuck.

    spawn_agent = False

    if (
        energy >= REPRODUCTION_THRESHOLD
        and
        memory["reproduction_cooldown"] <= 0
        and
        close_predator is None
        and
        not stuck
    ):

        spawn_agent = True

        memory["reproduction_cooldown"] = (
            REPRODUCTION_COOLDOWN
        )

    # ========================================================
    # RETURN ACTION
    # ========================================================

    return ActionRequest(
        agent_id=agent_id,
        move_distance=float(move_distance),
        move_direction=float(
            ACTIONS[selected_action]
        ),
        turn_angle=float(turn_angle),
        spawn_agent=spawn_agent,
    )