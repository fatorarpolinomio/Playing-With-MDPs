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
