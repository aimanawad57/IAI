from Agent import Agent, AgentGreedy
from WarehouseEnv import WarehouseEnv,delivery_reward_multiplier, manhattan_distance
import random
from func_timeout import func_timeout, FunctionTimedOut


EXPECTIMAX_ACTION_WEIGHTS = {
    "move north": 4,
    "charge": 4,
}

TIME_SAFETY_BUFFER = 0.18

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
    return 50*(robot.credit - other_robot.credit)


def tie_break_index(op: str):
    return TIE_BREAKING_ORDER.index(op)


def ordered_operators(env: WarehouseEnv, robot_id: int):
    return sorted(env.get_legal_operators(robot_id), key=tie_break_index)


# TODO: section a : 3
def smart_heuristic(env: WarehouseEnv, robot_id: int):
    my_robot = env.get_robot(robot_id)
    enemy_robot = env.get_robot((robot_id+1)%2)
    diff_credits = 20 * (5*my_robot.credit - 2*enemy_robot.credit)

    def dist_to_nearest_c(pos):
        return min(
            manhattan_distance(pos, charge_station.position)
            for charge_station in env.charge_stations
        )

    if my_robot.package:
        package = my_robot.package
        reward = manhattan_distance(package.position, package.destination) * delivery_reward_multiplier
        distance_to_destination = manhattan_distance(my_robot.position, package.destination)
        distance_to_charger = dist_to_nearest_c(my_robot.position)
        distance_from_destination_to_charger = dist_to_nearest_c(package.destination)
        dropoff_ready_bonus = 1200 if my_robot.position == package.destination else 0

        if my_robot.battery >= distance_to_destination + distance_from_destination_to_charger:
            my_delivery_value = (
                1400
                + 50 * reward
                - 80 * distance_to_destination
                + 200 * my_robot.battery
                + dropoff_ready_bonus
            )
        elif my_robot.credit > 0 and my_robot.battery >= distance_to_charger:
            my_delivery_value = 400 - 80 * distance_to_charger + 200 * my_robot.battery
        elif my_robot.battery >= distance_to_destination:
            my_delivery_value = (
                1000
                + 40 * reward
                - 80 * distance_to_destination
                + 200 * my_robot.battery
                + dropoff_ready_bonus
            )
        else:
            my_delivery_value = -100000

    else:
        best_reachable_package_opportunity = None
        nearest_package_distance = None

        for package in env.packages:
            if not package.on_board:
                continue

            distance_to_package = manhattan_distance(my_robot.position, package.position)
            distance_package_to_destination = manhattan_distance(package.position, package.destination)
            reward = distance_package_to_destination * delivery_reward_multiplier
            total_distance = distance_to_package + distance_package_to_destination
            full_safe_distance = total_distance + dist_to_nearest_c(package.destination)
            package_opportunity = reward - total_distance
            if distance_to_package == 0:
                package_opportunity += 30

            if nearest_package_distance is None or distance_to_package < nearest_package_distance:
                nearest_package_distance = distance_to_package

            if my_robot.battery >= full_safe_distance:
                if (
                    best_reachable_package_opportunity is None
                    or package_opportunity > best_reachable_package_opportunity
                ):
                    best_reachable_package_opportunity = package_opportunity

        distance_to_charger = dist_to_nearest_c(my_robot.position)

        if best_reachable_package_opportunity is not None:
            my_delivery_value = 500 + 50 * best_reachable_package_opportunity + 200 * my_robot.battery
        elif my_robot.credit > 0 and my_robot.battery >= distance_to_charger:
            my_delivery_value = 300 - 80 * distance_to_charger + 200 * my_robot.battery
        elif nearest_package_distance is not None and my_robot.battery >= nearest_package_distance:
            my_delivery_value = 100 - 60 * nearest_package_distance + 200 * my_robot.battery
        else:
            my_delivery_value = -100000
    
    return diff_credits + my_delivery_value
    # TODO: section a : 3

   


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
            return func_timeout(max(0.001, time_limit - TIME_SAFETY_BUFFER), self.iterative_d, args=(env, agent_id))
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
            return func_timeout(max(0.001, time_limit - TIME_SAFETY_BUFFER), self.iterative_d, args=(env, agent_id))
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
