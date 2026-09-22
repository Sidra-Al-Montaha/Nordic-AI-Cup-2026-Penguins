# final model

import random
import numpy as np

from src.utils.DTOs import ActionRequest


# ============================================================
# PARAMETERS
# ============================================================

EXPLORATION_DURATION = 60

ESCAPE_DURATION = 20
PREDATOR_ESCAPE_DURATION = 10

STUCK_HISTORY_LENGTH = 10
STUCK_THRESHOLD = 3

OBSTACLE_DANGER_DISTANCE = 20
OBSTACLE_WARNING_DISTANCE = 50

PREDATOR_DANGER_DISTANCE = 130
PREDATOR_CLOSE_DISTANCE = 80

REPRODUCTION_THRESHOLD = 300
REPRODUCTION_COOLDOWN = 100

SPRINT_ENERGY_THRESHOLD = 0.55
VERY_LOW_ENERGY_THRESHOLD = 0.20


# Relative movement directions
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


agent_memory = {}


# ============================================================
# HELPERS
# ============================================================

def closest_object(objects):
    if not objects:
        return None

    return min(objects, key=lambda obj: obj["distance"])


def angle_difference(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def action_closest_to_angle(angle):
    return min(
        range(len(ACTIONS)),
        key=lambda i: abs(angle_difference(ACTIONS[i], angle))
    )


def normalise_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


# ============================================================
# EDGE GEOMETRY
# ============================================================

def closest_edge_info(edges):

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

        # Exploration
        "exploration_action": 0,
        "exploration_timer": 0,

        # Predator escape
        "predator_action": 0,
        "predator_timer": 0,

        # Obstacle escape
        "escape_action": 0,
        "escape_timer": 0,

        # Obstacle side commitment
        "obstacle_side": 1,
        "obstacle_timer": 0,

        # Fruit approach
        "fruit_side": 1,
        "fruit_angle": None,

        # Stuck detection
        "obstacle_distances": [],
        "stuck_counter": 0,

        # Anti-wiggle
        "recent_actions": [],
        "wiggle_counter": 0,

        # Reproduction
        "reproduction_cooldown": 0,
    }


# ============================================================
# EXPLORATION
# ============================================================

def choose_exploration_action(rng):

    # Mostly forward, with occasional larger turns.
    # This produces travelling rather than random wandering.
    choices = [
        0, 0, 0, 0, 0,
        1, 1,
        7, 7,
        2,
        6,
        3,
        5,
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

    if len(history) > STUCK_HISTORY_LENGTH:
        history.pop(0)

    if len(history) < 7:
        return False

    variation = max(history) - min(history)

    if variation < 5:

        memory["stuck_counter"] += 1

    else:

        memory["stuck_counter"] = max(
            0,
            memory["stuck_counter"] - 2
        )

    return memory["stuck_counter"] >= STUCK_THRESHOLD


# ============================================================
# WIGGLE DETECTION
# ============================================================

def update_wiggle_state(memory, action):

    history = memory["recent_actions"]

    history.append(action)

    if len(history) > 10:
        history.pop(0)

    if len(history) < 7:
        return False

    switches = 0

    for i in range(1, len(history)):

        previous = history[i - 1]
        current = history[i]

        difference = abs(current - previous)

        if difference in (1, 2, 6, 7):
            switches += 1

    return switches >= 6


# ============================================================
# ESCAPE DIRECTION
# ============================================================

def choose_escape_action(rng):

    return rng.choice([
        2,
        2,
        6,
        6,
        1,
        7,
        3,
        5,
    ])


# ============================================================
# PREDATOR ESCAPE
# ============================================================

def predator_action(
    predator,
    memory,
    energy
):

    predator_angle = predator["angle"]

    # Directly away from predator.
    away_angle = normalise_angle(
        predator_angle + np.pi
    )

    # Two possible sideways escape directions.
    left_angle = normalise_angle(
        predator_angle + np.pi / 2
    )

    right_angle = normalise_angle(
        predator_angle - np.pi / 2
    )

    # At very close distance, run directly away.
    if predator["distance"] < PREDATOR_CLOSE_DISTANCE:

        desired_angle = away_angle

    else:

        # Mostly sideways + away. This makes it harder for
        # the predator to follow the same trajectory.
        if memory["predator_action"] % 2 == 0:
            desired_angle = normalise_angle(
                0.65 * away_angle
                + 0.35 * left_angle
            )
        else:
            desired_angle = normalise_angle(
                0.65 * away_angle
                + 0.35 * right_angle
            )

    selected_action = action_closest_to_angle(
        desired_angle
    )

    # Sprint whenever there is enough energy.
    if energy > 100:
        move_distance = 20.0
    else:
        move_distance = 10.0

    return selected_action, move_distance


# ============================================================
# OBSTACLE HANDLING
# ============================================================

def obstacle_action(
    selected_action,
    edges,
    move_distance,
    memory,
    rng
):

    info = closest_edge_info(edges)

    if info is None:
        return selected_action, move_distance

    _, distance, edge_angle = info


    # --------------------------------------------------------
    # DANGER
    # --------------------------------------------------------

    if distance < OBSTACLE_DANGER_DISTANCE:

        if memory["obstacle_timer"] <= 0:

            # Commit to one side.
            if edge_angle >= 0:
                memory["obstacle_side"] = -1
            else:
                memory["obstacle_side"] = 1

            # Sometimes choose the other side.
            if rng.random() < 0.30:
                memory["obstacle_side"] *= -1

            memory["obstacle_timer"] = 14

        if memory["obstacle_side"] > 0:
            selected_action = 1
        else:
            selected_action = 7

        memory["obstacle_timer"] -= 1

        move_distance = min(
            move_distance,
            7.0
        )

        return selected_action, move_distance


    # --------------------------------------------------------
    # WARNING
    # --------------------------------------------------------

    if distance < OBSTACLE_WARNING_DISTANCE:

        if abs(edge_angle) < np.pi / 2:

            if memory["obstacle_timer"] <= 0:

                if edge_angle >= 0:
                    memory["obstacle_side"] = -1
                else:
                    memory["obstacle_side"] = 1

                memory["obstacle_timer"] = 7

            if memory["obstacle_side"] > 0:
                selected_action = 1
            else:
                selected_action = 7

            memory["obstacle_timer"] -= 1

            move_distance = min(
                move_distance,
                10.0
            )

    return selected_action, move_distance


# ============================================================
# FRUIT APPROACH
# ============================================================

def fruit_action(
    fruit,
    memory
):

    fruit_angle = fruit["angle"]
    fruit_distance = fruit["distance"]


    # Reset the sideways offset when a new fruit direction
    # is substantially different.
    if memory["fruit_angle"] is None:

        memory["fruit_side"] *= -1

        memory["fruit_angle"] = fruit_angle

    elif abs(
        angle_difference(
            fruit_angle,
            memory["fruit_angle"]
        )
    ) > 0.8:

        memory["fruit_side"] *= -1

        memory["fruit_angle"] = fruit_angle


    # Small sideways offset prevents agents from converging
    # on exactly the same point.
    target_angle = normalise_angle(
        fruit_angle
        + memory["fruit_side"] * 0.15
    )

    selected_action = action_closest_to_angle(
        target_angle
    )


    # --------------------------------------------------------
    # Movement speed
    # --------------------------------------------------------

    if fruit_distance > 60:

        move_distance = 20.0

    elif fruit_distance > 25:

        move_distance = 10.0

    else:

        move_distance = min(
            8.0,
            max(2.0, fruit_distance)
        )


    turn_angle = np.clip(
        target_angle * 0.35,
        -np.pi / 6,
        np.pi / 6
    )

    return (
        selected_action,
        move_distance,
        turn_angle
    )


# ============================================================
# MAIN POLICY
# ============================================================

def action_decision(
    observation_response: dict,
    rng: random.Random
):

    agent_id = observation_response["agent_id"]

    observations = observation_response["observations"]

    energy = observation_response["energy"]

    max_energy = observation_response["max_energy"]

    speed = observation_response["speed"]

    sprint_speed = observation_response["sprint_speed"]


    # --------------------------------------------------------
    # MEMORY
    # --------------------------------------------------------

    if agent_id not in agent_memory:

        agent_memory[agent_id] = create_memory()

    memory = agent_memory[agent_id]


    # --------------------------------------------------------
    # OBJECTS
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # TIMERS
    # --------------------------------------------------------

    if memory["reproduction_cooldown"] > 0:
        memory["reproduction_cooldown"] -= 1

    if memory["obstacle_timer"] > 0:
        memory["obstacle_timer"] -= 1


    # --------------------------------------------------------
    # STUCK
    # --------------------------------------------------------

    stuck = update_stuck_state(
        memory,
        edges
    )


    selected_action = 0
    move_distance = speed
    turn_angle = 0.0


    # ========================================================
    # 1. PREDATOR
    # ========================================================

    close_predator = None

    if predators:

        predator = closest_object(predators)

        if predator["distance"] < PREDATOR_DANGER_DISTANCE:

            close_predator = predator


    if close_predator is not None:

        # Pick a new escape side when entering predator mode.
        if memory["predator_timer"] <= 0:

            memory["predator_action"] = rng.choice([
                0, 1, 2, 3
            ])

            memory["predator_timer"] = (
                PREDATOR_ESCAPE_DURATION
            )


        selected_action, move_distance = predator_action(
            close_predator,
            memory,
            energy
        )

        memory["predator_timer"] -= 1


        # Strong turn away from predator.
        away_angle = normalise_angle(
            close_predator["angle"] + np.pi
        )

        turn_angle = np.clip(
            away_angle * 0.55,
            -np.pi / 2,
            np.pi / 2
        )


    # ========================================================
    # 2. STUCK
    # ========================================================

    elif stuck:

        if memory["escape_timer"] <= 0:

            memory["escape_action"] = (
                choose_escape_action(rng)
            )

            memory["escape_timer"] = (
                ESCAPE_DURATION
            )

            memory["obstacle_timer"] = 0


        selected_action = (
            memory["escape_action"]
        )

        memory["escape_timer"] -= 1

        move_distance = 10.0

        turn_angle = np.clip(
            ACTIONS[selected_action] * 0.7,
            -np.pi / 2,
            np.pi / 2
        )


    # ========================================================
    # 3. FRUIT
    # ========================================================

    elif fruits:

        fruit = closest_object(fruits)

        (
            selected_action,
            move_distance,
            turn_angle
        ) = fruit_action(
            fruit,
            memory
        )

        memory["exploration_timer"] = 0


    # ========================================================
    # 4. EXPLORATION
    # ========================================================

    else:

        memory["fruit_angle"] = None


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


        # Sprint during exploration when energy is healthy.
        if energy > max_energy * SPRINT_ENERGY_THRESHOLD:

            move_distance = sprint_speed

        else:

            move_distance = speed


        # Make a moderate turn only at the beginning of
        # a new exploration segment.
        if (
            memory["exploration_timer"]
            == EXPLORATION_DURATION - 1
        ):

            turn_angle = np.clip(
                ACTIONS[selected_action] * 0.55,
                -np.pi / 3,
                np.pi / 3
            )


    # ========================================================
    # 5. OBSTACLE AVOIDANCE
    # ========================================================

    if (
        close_predator is None
        and not stuck
    ):

        selected_action, move_distance = (
            obstacle_action(
                selected_action,
                edges,
                move_distance,
                memory,
                rng
            )
        )


    # ========================================================
    # 6. WIGGLE DETECTION
    # ========================================================

    wiggling = update_wiggle_state(
        memory,
        selected_action
    )


    if (
        wiggling
        and close_predator is None
        and not stuck
    ):

        # Completely break the oscillation.
        memory["escape_action"] = (
            choose_escape_action(rng)
        )

        memory["escape_timer"] = 12

        selected_action = (
            memory["escape_action"]
        )

        move_distance = 10.0

        turn_angle = np.clip(
            ACTIONS[selected_action] * 0.8,
            -np.pi / 2,
            np.pi / 2
        )

        memory["recent_actions"].clear()


    # ========================================================
    # 7. ENERGY MANAGEMENT
    # ========================================================

    if energy < max_energy * VERY_LOW_ENERGY_THRESHOLD:

        # Do not sprint when starving.
        move_distance = speed


    elif (
        energy > max_energy * SPRINT_ENERGY_THRESHOLD
        and move_distance >= speed
        and close_predator is None
        and not stuck
    ):

        # Fast travel when energy is abundant.
        move_distance = sprint_speed


    # ========================================================
    # 8. REPRODUCTION
    # ========================================================

    spawn_agent = False

    if (
        energy >= REPRODUCTION_THRESHOLD
        and memory["reproduction_cooldown"] <= 0
        and close_predator is None
        and not stuck
    ):

        spawn_agent = True

        memory["reproduction_cooldown"] = (
            REPRODUCTION_COOLDOWN
        )


    # ========================================================
    # RETURN
    # ========================================================

    return ActionRequest(

        agent_id=agent_id,

        move_distance=float(
            move_distance
        ),

        move_direction=float(
            ACTIONS[selected_action]
        ),

        turn_angle=float(
            turn_angle
        ),

        spawn_agent=spawn_agent,
    )