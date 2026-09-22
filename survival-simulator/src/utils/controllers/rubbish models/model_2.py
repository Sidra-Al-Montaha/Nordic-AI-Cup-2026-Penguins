import random
import numpy as np

from src.utils.DTOs import ActionRequest


# ============================================================
# PARAMETERS
# ============================================================

EXPLORATION_DURATION = 45

ESCAPE_DURATION = 18
PREDATOR_DURATION = 6

STUCK_HISTORY_LENGTH = 10
STUCK_THRESHOLD = 3

OBSTACLE_DANGER_DISTANCE = 22
OBSTACLE_WARNING_DISTANCE = 45

FRUIT_AVOID_DISTANCE = 18

REPRODUCTION_THRESHOLD = 300
REPRODUCTION_COOLDOWN = 100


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
# BASIC HELPERS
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

        # Projection of the origin onto the edge
        t = -(x1 * dx + y1 * dy) / length_squared

        t = max(0.0, min(1.0, t))

        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        distance = np.hypot(closest_x, closest_y)

        if distance < closest_distance:

            closest_distance = distance

            closest_angle = np.arctan2(
                closest_y,
                closest_x
            )

            closest_edge = edge

    if closest_edge is None:
        return None

    return closest_edge, closest_distance, closest_angle


# ============================================================
# MEMORY
# ============================================================

def create_memory():

    return {

        # Exploration
        "exploration_action": 0,
        "exploration_timer": 0,

        # Predator
        "predator_action": 0,
        "predator_timer": 0,

        # Obstacle escape
        "escape_action": 0,
        "escape_timer": 0,

        # Fruit approach
        "fruit_side": 1,
        "fruit_target_angle": None,

        # Obstacle side commitment
        "obstacle_side": 0,
        "obstacle_timer": 0,

        # Stuck detection
        "obstacle_distances": [],
        "stuck_counter": 0,

        # Direction switching detection
        "recent_actions": [],

        # Reproduction
        "reproduction_cooldown": 0,
    }


# ============================================================
# EXPLORATION
# ============================================================

def choose_exploration_action(rng):

    choices = [
        0, 0, 0,
        1, 1,
        7, 7,
        2,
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

    if len(history) > STUCK_HISTORY_LENGTH:
        history.pop(0)

    if len(history) < 7:
        return False

    variation = max(history) - min(history)

    if variation < 6:

        memory["stuck_counter"] += 1

    else:

        memory["stuck_counter"] = max(
            0,
            memory["stuck_counter"] - 2
        )

    return memory["stuck_counter"] >= STUCK_THRESHOLD


# ============================================================
# DETECT WIGGLING
# ============================================================

def update_wiggle_state(memory, selected_action):

    history = memory["recent_actions"]

    history.append(selected_action)

    if len(history) > 8:
        history.pop(0)

    if len(history) < 6:
        return False

    # Look for repeated left/right oscillation.
    switches = 0

    for i in range(1, len(history)):

        a = history[i - 1]
        b = history[i]

        if abs(a - b) in (1, 2, 6, 7):
            switches += 1

    return switches >= 5


# ============================================================
# CHOOSE AN ESCAPE DIRECTION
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
    # VERY CLOSE TO OBSTACLE
    # --------------------------------------------------------

    if distance < OBSTACLE_DANGER_DISTANCE:

        # If we are not already committed to a side,
        # choose one.
        if memory["obstacle_timer"] <= 0:

            if edge_angle > 0:
                memory["obstacle_side"] = -1
            else:
                memory["obstacle_side"] = 1

            # Occasionally choose the opposite side.
            if rng.random() < 0.35:
                memory["obstacle_side"] *= -1

            memory["obstacle_timer"] = 12

        side = memory["obstacle_side"]

        if side > 0:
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
    # MODERATELY CLOSE
    # --------------------------------------------------------

    if distance < OBSTACLE_WARNING_DISTANCE:

        # Only interfere when the obstacle is actually
        # in front of us.
        if abs(edge_angle) < np.pi / 2:

            if memory["obstacle_timer"] <= 0:

                if edge_angle > 0:
                    memory["obstacle_side"] = -1
                else:
                    memory["obstacle_side"] = 1

                memory["obstacle_timer"] = 6

            side = memory["obstacle_side"]

            if side > 0:
                selected_action = 1
            else:
                selected_action = 7

            memory["obstacle_timer"] -= 1

            move_distance = min(
                move_distance,
                9.0
            )

    return selected_action, move_distance


# ============================================================
# FRUIT APPROACH
# ============================================================

def fruit_action(fruit, memory):

    fruit_angle = fruit["angle"]
    fruit_distance = fruit["distance"]

    # --------------------------------------------------------
    # When approaching a fruit, do not always aim directly
    # at its centre.
    #
    # A small persistent sideways offset prevents several
    # agents from collapsing onto exactly the same point.
    # --------------------------------------------------------

    if memory["fruit_target_angle"] is None:

        memory["fruit_side"] *= -1

        memory["fruit_target_angle"] = (
            fruit_angle
            + memory["fruit_side"] * 0.20
        )

    else:

        # If the target changes substantially, reset the
        # approach direction.
        if abs(
            angle_difference(
                fruit_angle,
                memory["fruit_target_angle"]
            )
        ) > 0.8:

            memory["fruit_side"] *= -1

            memory["fruit_target_angle"] = (
                fruit_angle
                + memory["fruit_side"] * 0.20
            )

    target_angle = memory["fruit_target_angle"]

    selected_action = action_closest_to_angle(
        target_angle
    )

    move_distance = 10.0

    # Slow down when extremely close.
    if fruit_distance < 30:

        move_distance = min(
            move_distance,
            max(3.0, fruit_distance)
        )

    turn_angle = np.clip(
        target_angle * 0.45,
        -np.pi / 6,
        np.pi / 6
    )

    return selected_action, move_distance, turn_angle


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
    # CLASSIFY OBJECTS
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
    # STUCK DETECTION
    # --------------------------------------------------------

    stuck = update_stuck_state(
        memory,
        edges
    )


    # --------------------------------------------------------
    # DEFAULT
    # --------------------------------------------------------

    selected_action = 0

    move_distance = speed

    turn_angle = 0.0


    # ========================================================
    # 1. PREDATOR
    # ========================================================

    close_predator = None

    if predators:

        predator = closest_object(predators)

        if predator["distance"] < 120:

            close_predator = predator


    if close_predator is not None:

        predator = close_predator

        away_angle = (
            predator["angle"]
            + np.pi
        )

        desired_action = action_closest_to_angle(
            away_angle
        )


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


        if energy > max_energy * 0.25:

            move_distance = sprint_speed

        else:

            move_distance = speed


        turn_angle = np.clip(
            away_angle * 0.4,
            -np.pi / 3,
            np.pi / 3
        )


    # ========================================================
    # 2. ESCAPE FROM STUCK STATE
    # ========================================================

    elif stuck:

        if memory["escape_timer"] <= 0:

            memory["escape_action"] = (
                choose_escape_action(rng)
            )

            memory["escape_timer"] = (
                ESCAPE_DURATION
            )


        selected_action = (
            memory["escape_action"]
        )

        memory["escape_timer"] -= 1

        move_distance = speed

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

        (
            selected_action,
            move_distance,
            turn_angle
        ) = fruit_action(
            fruit,
            memory
        )

        # We have found food, so exploration should stop.
        memory["exploration_timer"] = 0


    # ========================================================
    # 4. EXPLORATION
    # ========================================================

    else:

        # Forget old fruit approach.
        memory["fruit_target_angle"] = None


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


        # Only turn when beginning a new exploration segment.
        if (
            memory["exploration_timer"]
            == EXPLORATION_DURATION - 1
        ):

            turn_angle = np.clip(
                ACTIONS[selected_action] * 0.6,
                -np.pi / 4,
                np.pi / 4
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
    # 6. DETECT DIRECTIONAL WIGGLING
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

        # Break the oscillation.
        memory["escape_action"] = (
            choose_escape_action(rng)
        )

        memory["escape_timer"] = 10

        selected_action = (
            memory["escape_action"]
        )

        move_distance = speed

        turn_angle = np.clip(
            ACTIONS[selected_action],
            -np.pi / 2,
            np.pi / 2
        )

        memory["recent_actions"].clear()


    # ========================================================
    # 7. LOW ENERGY
    # ========================================================

    if energy < max_energy * 0.20:

        move_distance = speed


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