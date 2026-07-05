from Agent import Agent, AgentGreedy
from WarehouseEnv import WarehouseEnv, manhattan_distance
import random
from func_timeout import func_timeout, FunctionTimedOut


EXPECTIMAX_ACTION_WEIGHTS = {
    "move north": 4,
    "charge": 4,
}

TIE_BREAKING_ORDER = [
    "drop off",
    "pick up",
    "charge",
    "move north",
    "move east",
    "move south",
    "move west",
    "park",
]


def utility(env: WarehouseEnv, robot_id: int):
    robot = env.get_robot(robot_id)
    other_robot = env.get_robot((robot_id + 1) % 2)
    return 20*(robot.credit - other_robot.credit)


def tie_break_index(op: str):
    return TIE_BREAKING_ORDER.index(op)


def ordered_operators(env: WarehouseEnv, robot_id: int):
    return sorted(env.get_legal_operators(robot_id), key=tie_break_index)


# TODO: section a : 3
def smart_heuristic(env: WarehouseEnv, robot_id: int):
    my_robot = env.get_robot(robot_id)
    enemy_robot = env.get_robot((robot_id+1)%2)
    diff_credits = 20 * (my_robot.credit - enemy_robot.credit)

    my_delivery_value = 0
    my_opportunity = 0
    my_target_distance = 0
    my_target_final_position = None
    my_target_package = None
    if my_robot.package:
        package = my_robot.package
        reward = manhattan_distance(package.position, package.destination) * 3
        my_target_distance = manhattan_distance(my_robot.position, package.destination)
        my_target_final_position = package.destination
        my_delivery_value = reward - my_target_distance
    else:
        best_package_opportunity = None
        for package in env.packages:
            if not package.on_board:
                continue

            package_dist = manhattan_distance(package.position, package.destination)
            reward = package_dist * 3
            total_distance = (
                manhattan_distance(my_robot.position, package.position)
                + package_dist
            )
            package_opportunity = reward - total_distance
            if best_package_opportunity is None or package_opportunity > best_package_opportunity:
                best_package_opportunity = package_opportunity
                my_target_distance = total_distance
                my_target_final_position = package.destination
                my_target_package = package

        if best_package_opportunity is not None:
            my_opportunity = max(0, best_package_opportunity)

    enemy_delivery_threat = 0
    if enemy_robot.package:
        package = enemy_robot.package
        reward = manhattan_distance(package.position, package.destination) * 3
        enemy_distance = manhattan_distance(enemy_robot.position, package.destination)
        enemy_delivery_threat = max(0, reward - enemy_distance)

    enemy_opportunity = 0
    if not enemy_robot.package:
        for package in env.packages:
            if not package.on_board:
                continue

            package_dist = manhattan_distance(package.position, package.destination)
            reward = package_dist * 3
            enemy_dist = (
                manhattan_distance(enemy_robot.position, package.position)
                + package_dist
            )
            enemy_opportunity = max(enemy_opportunity, reward - enemy_dist)

    distance_to_nearest_charger = 0
    if env.charge_stations:
        distance_to_nearest_charger = min(
            manhattan_distance(my_robot.position, charge_station.position)
            for charge_station in env.charge_stations
        )

    battery_risk = 0
    if my_target_final_position is not None and env.charge_stations:
        distance_from_target_to_charger = min(
            manhattan_distance(my_target_final_position, charge_station.position)
            for charge_station in env.charge_stations
        )
        if my_robot.battery < my_target_distance + distance_from_target_to_charger:
            battery_risk = 1

    if my_robot.credit <= 0 or (
        my_robot.package and my_robot.position == my_robot.package.destination
    ):
        battery_risk = 0

    contested_package_penalty = 0
    if not my_robot.package and not enemy_robot.package and my_target_package is not None:
        my_distance_to_package = manhattan_distance(my_robot.position, my_target_package.position)
        enemy_distance_to_package = manhattan_distance(enemy_robot.position, my_target_package.position)
        contested_package_penalty = max(0, my_distance_to_package - enemy_distance_to_package)
    safe_factor = 0 if battery_risk else 1
    return (
        diff_credits
        + 6 * my_delivery_value * safe_factor
        + 4 * my_opportunity * safe_factor
        - 6 * enemy_delivery_threat * safe_factor
        - 4 * enemy_opportunity * safe_factor
        - 50 * battery_risk
        - 5 * contested_package_penalty * safe_factor
        - 10 * battery_risk * distance_to_nearest_charger
    )


# TODO: section b : fixed-depth helper for deterministic grading
def minimax_decision(env: WarehouseEnv, robot_id: int, depth: int, heuristic_fn=None):
    if not heuristic_fn:
        heuristic_fn = smart_heuristic

    def minimax_value(state: WarehouseEnv, current_robot: int, remaining_depth: int):
        if state.done():
            return utility(state, robot_id)
        if remaining_depth == 0:
            return heuristic_fn(state, robot_id)

        next_robot = (current_robot + 1) % 2
        if current_robot == robot_id:
            best_value = float('-inf')
            for op in ordered_operators(state, current_robot):
                child = state.clone()
                child.apply_operator(current_robot, op)
                value = minimax_value(child, next_robot, remaining_depth - 1)
                best_value = max(best_value, value)
        else:
            best_value = float('inf')
            for op in ordered_operators(state, current_robot):
                child = state.clone()
                child.apply_operator(current_robot, op)
                value = minimax_value(child, next_robot, remaining_depth - 1)
                best_value = min(best_value, value)

        return best_value

    m_max = float('-inf')
    res_op = None
    for op in ordered_operators(env, robot_id):
        child = env.clone()
        child.apply_operator(robot_id, op)
        value = minimax_value(child, (robot_id + 1) % 2, depth - 1)
        if value > m_max:
            m_max = value
            res_op = op
        elif value == m_max and tie_break_index(op) < tie_break_index(res_op):
            res_op = op

    return res_op



# TODO: section c : fixed-depth helper for deterministic grading
def alphabeta_decision(env: WarehouseEnv, robot_id: int, depth: int, heuristic_fn=None):
    if not heuristic_fn:
        heuristic_fn = smart_heuristic

    def alphabeta_value(state: WarehouseEnv, current_robot: int, remaining_depth: int ,alpha , beta):
        if state.done():
            return utility(state, robot_id)
        if remaining_depth == 0:
            return heuristic_fn(state, robot_id)

        next_robot = (current_robot + 1) % 2
        if current_robot == robot_id:
            best_value = float('-inf')
            for op in ordered_operators(state, current_robot):
                child = state.clone()
                child.apply_operator(current_robot, op)
                value = alphabeta_value(child,next_robot,remaining_depth-1,alpha,beta)
                best_value = max(best_value, value)
                if best_value >= beta :
                    return best_value
                alpha = max(alpha,best_value)
        else:
            best_value = float('inf')
            for op in ordered_operators(state, current_robot):
                child = state.clone()
                child.apply_operator(current_robot, op)
                value = alphabeta_value(child,next_robot,remaining_depth-1,alpha,beta)
                best_value = min(best_value, value) 
                if best_value <= alpha :
                    return best_value
                beta = min(beta,best_value)      
        return best_value
    

    alpha = float('-inf')
    m_max = float('-inf')
    res_op = None
    for op in ordered_operators(env, robot_id):
        child = env.clone()
        child.apply_operator(robot_id, op)
        value = alphabeta_value(child, (robot_id + 1) % 2, depth - 1 , alpha ,float('inf'))
        if value > m_max:
            m_max = value
            res_op = op
        elif value == m_max and tie_break_index(op) < tie_break_index(res_op):
            res_op = op
        alpha = max(alpha , m_max)

    return res_op

# TODO: section d : fixed-depth helper for deterministic grading
def expectimax_decision(env: WarehouseEnv, robot_id: int, depth: int, heuristic_fn=None):
    """
    Return the selected legal operator using depth-limited expectimax.
    The opponent's legal actions are weighted by EXPECTIMAX_ACTION_WEIGHTS;
    every legal action not in the dictionary has weight 1.
    If heuristic_fn is None, use smart_heuristic.
    Ties must be broken according to TIE_BREAKING_ORDER.
    """
    raise NotImplementedError()


class AgentGreedyImproved(AgentGreedy):
    def heuristic(self, env: WarehouseEnv, robot_id: int):
        return smart_heuristic(env, robot_id)


class AgentMinimax(Agent):
    # TODO: section b : 4
    def best_tie_breaking_operator(self, env: WarehouseEnv, agent_id):
        legal_ops = env.get_legal_operators(agent_id)
        return min(legal_ops, key=lambda op: TIE_BREAKING_ORDER.index(op))

    def iterative_d(self, env: WarehouseEnv, agent_id):
        depth = 1
        while depth <= env.num_steps:
            op = minimax_decision(env, agent_id, depth)
            if op is not None:
                self.best_op = op
            depth += 1
        return self.best_op

    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        self.best_op = self.best_tie_breaking_operator(env, agent_id)
        try:
            return func_timeout(time_limit * 0.75, self.iterative_d, args=(env, agent_id))
        except FunctionTimedOut:
            return self.best_op

class AgentAlphaBeta(Agent):
    # TODO: section c : 1
    def best_tie_breaking_operator(self, env: WarehouseEnv, agent_id):
        legal_ops = env.get_legal_operators(agent_id)
        return min(legal_ops, key=lambda op: TIE_BREAKING_ORDER.index(op))


    def iterative_d(self, env: WarehouseEnv, agent_id):
        depth = 1
        while depth <= env.num_steps:
            op = alphabeta_decision(env, agent_id, depth)
            if op is not None:
                self.best_op = op
            depth += 1
        return self.best_op

    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        self.best_op = self.best_tie_breaking_operator(env, agent_id)
        try:
            return func_timeout(time_limit * 0.75, self.iterative_d, args=(env, agent_id))
        except FunctionTimedOut:
            return self.best_op


class AgentExpectimax(Agent):
    # TODO: section d : 3
    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        op = None
        


# here you can check specific paths to get to know the environment
class AgentHardCoded(Agent):
    def __init__(self):
        self.step = 0
        # specifiy the path you want to check - if a move is illegal - the agent will choose a random move
        self.trajectory = ["move north", "move east", "move north", "move north", "pick_up", "move east", "move east",
                           "move south", "move south", "move south", "move south", "drop_off"]

    def run_step(self, env: WarehouseEnv, robot_id, time_limit):
        if self.step == len(self.trajectory):
            return self.run_random_step(env, robot_id, time_limit)
        else:
            op = self.trajectory[self.step]
            if op not in env.get_legal_operators(robot_id):
                op = self.run_random_step(env, robot_id, time_limit)
            self.step += 1
            return op

    def run_random_step(self, env: WarehouseEnv, robot_id, time_limit):
        operators, _ = self.successors(env, robot_id)

        return random.choice(operators)
