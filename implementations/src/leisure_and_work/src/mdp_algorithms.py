from dataclasses import dataclass

import numpy as np
import environment

# ----------------------------------------------------------------------
# Histórico de convergência (usado por visuals.py)
# ----------------------------------------------------------------------
def _snapshot(history, state_values, policy, delta, phase):
    """Grava uma cópia do estado atual do algoritmo em `history`."""
    history.append({
        "sweep": len(history) + 1,           # nº da varredura (1, 2, 3, ...)
        "phase": phase,                      # "value_iteration" | "eval" | "improve"
        "V": np.array(state_values, dtype=float),   # np.array já copia
        "policy": np.array(policy, dtype=int),
        "delta": float(delta),               # nan na fase "improve"
    })

# ----------------------------------------------------------------------
# Construindo o MDP
# ----------------------------------------------------------------------
@dataclass
class MDP:
    P: np.ndarray         # (A, S, S)
    R: np.ndarray         # (A, S, S)
    available: np.ndarray # (S, A)  True se a ∈ A(s)
    gamma: float

def build_lw_mdp(states : list, actions : list, works : list, transfunc, reward, gamma : float):

    if gamma < 0:
        raise ValueError("O gamma precisa ser maior do que zero")

    # Inicializações
    states_len, actions_len = len(states), len(actions)
    trans_probs, rewards = np.zeros((actions_len, states_len, states_len)), np.zeros((actions_len, states_len, states_len))

    # Construindo, com probabilidades de transição, uma matriz para cada ação -> lista de matrizes
    # Construindo uma matriz com recompensas para cada ação e transição -> lista de matrizes
    for action_index, action in enumerate(actions):
        for state_index, state in enumerate(states):
            for target_index, target in enumerate(states):
                trans_probs[action_index, state_index, target_index] = transfunc(target, state, works, action)
                rewards[action_index, state_index, target_index] = reward(state, action, target)
    if not np.allclose(trans_probs.sum(axis=2), 1):
        raise ValueError("Alguma linha de P não soma 1.")

    # Construindo matrizes de ações disponíveis para cada estado A(s)
    available = np.array([[action in state[1] for action in actions] for state in states])
    return MDP(P=trans_probs, R=reward, available=available, gamma=gamma)

def q_values(mdp, V):
    """Q[s, a] = Σ_s' P[a,s,s'] (R[a,s,s'] + γ V[s'])"""
    Q = (mdp.P * (mdp.R + mdp.gamma * V)).sum(axis=2).T
    return np.where(mdp.available, Q, -np.inf)   # a ∉ A(s) nunca é escolhida
# ----------------------------------------------------------------------
# Value Iteration
# ----------------------------------------------------------------------
def value_iteration(
    discount_rate: float,
    threshold: float,
    actions: list,
    states: list,
    work_list: list,
    transfunc_LW,
    history: list | None = None,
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
        if history is not None:
            _snapshot(history, state_values, optimal_policy, delta, "value_iteration")
    return optimal_policy, state_values

# ----------------------------------------------------------------------
# Policy Iteration
# ----------------------------------------------------------------------
def initial_policy(actions: list, states: list) -> list:
    """Política inicial válida: a primeira ação disponível em cada estado (índice)."""
    policy = []
    for s, state in enumerate(states):
        for action_index, action in enumerate(actions):
            if action in state[1]:
                policy.append(action_index)
                break
        else:
            raise ValueError(f"O estado {s} não possui nenhuma ação disponível.")
    return policy

def validate_policy(policy, actions, states):
    if len(policy) != len(states):
        raise ValueError("A política deve ter um elemento por estado.")
    for s, state in enumerate(states):
        a = policy[s]
        if not (0 <= a < len(actions)) or actions[a] not in state[1]:
            raise ValueError(f"π({s}) = {a} não pertence a A({s}) = {state[1]}.")

def policy_evaluation(
    policy: list,
    state_values: list,
    discount_rate: float,
    threshold: float,
    actions: list,
    states: list,
    work_list: list,
    transfunc_LW,
    history: list | None = None,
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
        if history is not None:
            _snapshot(history, state_values, policy, delta, "eval")
    return state_values

def policy_improvement(
    policy: list,
    state_values: list,
    policy_stable: bool,
    discount_rate: float,
    actions: list,
    states: list,
    work_list: list,
    transfunc_LW,
    history: list | None = None,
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

    if history is not None:
        _snapshot(history, state_values, policy, float("nan"), "improve")
    return policy_stable


def policy_iteration(
    policy: list,
    state_values: list,
    discount_rate: float,
    threshold: float,
    actions: list,
    states: list,
    work_list: list,
    transfunc_LW,
    history: list | None = None,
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
            transfunc_LW,
            history,
        )

        policy_stable = policy_improvement(
            policy,
            state_values,
            policy_stable,
            discount_rate,
            actions,
            states,
            work_list,
            transfunc_LW,
            history,
        )
    return state_values, policy
