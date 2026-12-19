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

def value_iteration(mdp, theta):
    V = np.zeros(mdp.P.shape[1])
    while True:
        V_new = q_values(mdp, V). max(axis=1)
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < theta:
            return V, q_values(mdp, V).argmax(axis=1)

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

def policy_evaluation(mdp, policy, V, theta):
    idx = np.arange(len(policy))
    P_pi = mdp.P[policy, idx]
    r_pi = (mdp.P * mdp.R).sum(axis=2)[policy, idx]
    while True:
        V_new = r_pi + mdp.gamma * P_pi @ V
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < theta:
            return V

def policy_improvement(mdp, policy, V, tol=1e-9):
    Q = q_values(mdp, V)
    idx = np.arange(len(policy))
    best = Q.argmax(axis=1)
    new = np.where(Q[idx, policy] >= Q[idx, best] - tol, policy, best) # só troca se melhorar
    return new, np.array_equal(new, policy)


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
