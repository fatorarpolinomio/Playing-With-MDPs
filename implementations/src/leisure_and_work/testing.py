import numpy as np
import matplotlib.pyplot as plt

import environment
import mdp_algorithms
import aux_funcs
import visuals
import ui

def log_test(actions: list, states: list, works : list):
    for action_index, action in enumerate(actions):
        print("-----------")
        print("TRANSIÇÕES PARA AÇÃO", action_index, ":")
        print("-----------")
        for start_state in states:
            line = []
            for target_state in states:
                result = environment.transfunc_LW(target_state, start_state, works, action)
                line.append(result)
            print(line)
    print("-----------")

def one_work_test():
    w0 = [0, 0, 0, 0, 0]
    w1 = [0, 4, 0.37, 0.16, 0.4]

    works = [w0, w1]
    actions = [w0, w1]

    s0 = [w0, [w0]]
    s1 = [w0, [w0, w1]]
    s2 = [w1, [w0]]
    s3 = [w1, [w0, w1]]

    states = [s0, s1, s2, s3]

    return actions, states, works

def two_work_test():
    w0 = [0, 0, 0, 0, 0]
    w1 = [0, 4, 0.37, 0.16, 0.4]
    w2 = [0, 7, 0.42, 0.132, 0.786]
    w3 = [0, 1, 0.1, 0.14, 0.8]

    works = [w0, w1, w2, w3]
    actions = [w0, w1, w2, w3]

    states = aux_funcs.state_collection_creator(works)

    return actions, states, works


def apply_test(actions, states, works, discount_rate, delta):

    for state_index, state in enumerate(states):
        print("-----------")
        print("Estado", "[",state_index, "]:")
        print("Trabalho atual: ", state[0])
        print("Trabalhos disponíveis: ", state[1])
        print("-----------")

    optimal_policy, state_values = mdp_algorithms.value_iteration(discount_rate, delta, actions, states, works, environment.transfunc_LW)
    print("-----------")
    print("Política ótima por estado:")
    print("-----------")
    for policy_index, policy in enumerate(optimal_policy):
        print("Estado [",policy_index,"] -> Ação:", policy)

    print("-----------")
    print("Valor de cada estado:")
    print("-----------")
    for value_index, value in enumerate(state_values):
        print("Estado [",value_index,"] -> Valor:", value)


def check_rows(states, actions, work_list, transfunc_LW, tol=1e-9):
    bad = []
    for si, s in enumerate(states):
        for ai, a in enumerate(actions):
            total = sum(transfunc_LW(t, s, work_list, a) for t in states)
            if abs(total - 1) > tol:
                bad.append((si, ai, round(total, 4)))
    return bad


def visual_test(actions, states, works, discount_rate, delta,
                compare_pi=True, animate=True, save_dir=None):
    """Roda Value Iteration (e, opcionalmente, Policy Iteration) gravando o histórico
    e mostra os gráficos de convergência. `save_dir` salva PNGs e o GIF."""
    # --- Value Iteration ---
    hist_vi = []
    mdp_algorithms.value_iteration(
        discount_rate, delta, actions, states, works, environment.transfunc_LW,
        history=hist_vi
    )
    print(f"Value Iteration: {len(hist_vi)} varreduras (Δ final = {hist_vi[-1]['delta']:.2e})")
    figs = visuals.show_all(
        hist_vi, threshold=delta, actions=actions, animate=animate,
        save_dir=save_dir, show=False
    )

    # --- Policy Iteration (comparação) ---
    if compare_pi:
        hist_pi = []
        policy = mdp_algorithms.initial_policy(actions, states)
        mdp_algorithms.policy_iteration(
            policy, np.zeros(len(states)), discount_rate, delta,
            actions, states, works, environment.transfunc_LW, history=hist_pi
        )
        n_improve = sum(h["phase"] == "improve" for h in hist_pi)
        print(f"Policy Iteration: {len(hist_pi)} varreduras ({n_improve} melhorias de política)")
        figs["vi_vs_pi"] = visuals.plot_vi_vs_pi(hist_vi, hist_pi, show=False)
        if save_dir:
            figs["vi_vs_pi"].savefig(f"{save_dir}/vi_vs_pi.png", dpi=130)

    plt.show()   # abre todas as janelas de uma vez (mantém `figs` referenciado)
    return figs

def ui_test(actions, states, works, discount_rate, delta, compare_pi=True, speed=10):
    """Abre a UI interativa e animada de convergência (Value Iteration e, opcionalmente,
    Policy Iteration). A janela bloqueia até ser fechada."""
    histories = {}

    hist_vi = []
    mdp_algorithms.value_iteration(
        discount_rate, delta, actions, states, works, environment.transfunc_LW,
        history=hist_vi
    )
    histories["Value Iteration"] = hist_vi

    if compare_pi:
        hist_pi = []
        policy = mdp_algorithms.initial_policy(actions, states)
        mdp_algorithms.policy_iteration(
            policy, np.zeros(len(states)), discount_rate, delta,
            actions, states, works, environment.transfunc_LW, history=hist_pi
        )
        histories["Policy Iteration"] = hist_pi

    # rótulos legíveis do seu modelo (ócio, trabalhos, estados ocupados em cinza)
    model = ui.describe_model(states, works, actions)
    return ui.launch_ui(histories, threshold=delta, actions=actions, speed=speed, **model)


actions, states, works = two_work_test()
apply_test(actions, states, works, 0.7, 1)
ui_test(actions, states, works, 0.7, 1e-6)
