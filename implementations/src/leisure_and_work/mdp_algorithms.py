import numpy as np
import environment

# Algoritmo adaptado da versão do livro Reinforcement Learning
def value_iteration(
    discount_rate: float,
    threshold: float,
    actions: list,
    states: list,
    work_list: list,
    transfunc_LW
):
    null_work = work_list[0]
    state_values = np.zeros(len(states))
    optimal_policy = np.zeros(len(states), dtype=int)
    delta = threshold + 1.0

    while delta > threshold:
        delta = 0.0
        for start_index, start_state in enumerate(states):
            # v <- V(s)
            old_value = state_values[start_index]
            best_action = actions[0]
            max_value = -1e9
            for action_index, action in enumerate(actions):
                if action not in start_state[1]:
                    continue  # A(s) = start_state[1]
                temp = 0.0
                for target_index, target_state in enumerate(states):
                    trans_prob = transfunc_LW(target_state, start_state, work_list, action)
                    # R(s, a, s'): a recompensa só é paga no turno em que o trabalho é concluído
                    reward = 0
                    if start_state[0] != null_work and target_state[0] == null_work:
                        reward = start_state[0][1]
                    temp += trans_prob * (reward + discount_rate * state_values[target_index])
                if temp > max_value:
                    max_value = temp
                    best_action = action_index
            # Atualizando a política ótima
            optimal_policy[start_index] = best_action
            # Atualizando o valor do estado
            state_values[start_index] = max_value
            # Pegando o maior valor entre os dois
            delta = max(delta, abs(old_value - state_values[start_index]))
            if not np.isfinite(delta):
                raise ValueError("Os valores divergiram: confira se cada linha da transição soma 1.")
    return optimal_policy, state_values


def policy_evaluation(
    policy : list,
    state_values : list,
    discount_rate : float,
    threshold : float,
    actions: list,
    states : list,
    work_list: list,
    transfunc_LW
):
    if threshold <= 0:
        raise ValueError("Delta menor ou igual a zero, coloque um valor maior que zero")

    null_work = work_list[0]
    delta = threshold + 1.0

    while delta > threshold:
        delta = 0.0
        for start_index, start_state in enumerate(states):
            # v <- V(s)
            old_value = state_values[start_index]
            temp = 0.0

            a = actions[policy[start_index]]
            for target_index, target_state in enumerate(states):
                trans_prob = transfunc_LW(target_state, start_state, work_list, a)
                # R(s, a, s'): a recompensa só é paga no turno em que o trabalho é concluído
                reward = 0
                if start_state[0] != null_work and target_state[0] == null_work:
                    reward = start_state[0][1]
                temp += trans_prob * (reward + discount_rate * state_values[target_index])
            state_values[start_index] = temp
            delta = max(delta, abs(old_value - state_values[start_index]))
            if not np.isfinite(delta):
                raise ValueError("Os valores divergiram: confira se cada linha da transição soma 1.")
    return state_values

def policy_improvement(
    policy : list,
    state_values : list,
    policy_stable : bool,
    discount_rate : float,
    actions: list,
    states : list,
    work_list: list,
    transfunc_LW
):
    null_work = work_list[0]
    for start_index, start_state in enumerate(states):
        old_action = policy[start_index]
        best_action = actions[0]
        max_value = -np.inf
        for action_index, action in enumerate(actions):
            if action not in start_state[1]:
                continue  # A(s) = start_state[1]
            temp = 0.0
            for target_index, target_state in enumerate(states):
                trans_prob = transfunc_LW(target_state, start_state, work_list, action)
                # R(s, a, s'): a recompensa só é paga no turno em que o trabalho é concluído
                reward = 0
                if start_state[0] != null_work and target_state[0] == null_work:
                    reward = start_state[0][1]
                temp += trans_prob * (reward + discount_rate * state_values[target_index])
            if temp > max_value:
                max_value = temp
                best_action = action_index
        # Atualizando a política
        policy[start_index] = best_action

        if old_action != policy[start_index]:
            policy_stable = False

    return policy_stable

def validate_policy(policy, actions, states):
    if len(policy) != len(states):
        raise ValueError("A política deve ter um elemento por estado.")
    for s, state in enumerate(states):
        a = policy[s]
        if not (0 <= a < len(actions)) or actions[a] not in state[1]:
            raise ValueError(f"π({s}) = {a} não pertence a A({s}) = {state[1]}.")

def policy_iteration(
    policy : list,
    state_values : list,
    discount_rate : float,
    threshold : float,
    actions: list,
    states : list,
    work_list: list,
    transfunc_LW
):
    validate_policy(policy, actions, states)
    policy_stable = False

    while not policy_stable:
        policy_stable = True
        policy_evaluation(
            policy,
            state_values,
            discount_rate,
            threshold,
            actions,
            states,
            work_list,
            transfunc_LW
        )

        policy_stable = policy_improvement(
            policy,
            state_values,
            policy_stable,
            discount_rate,
            actions,
            states,
            work_list,
            transfunc_LW
        )
    return state_values, policy
