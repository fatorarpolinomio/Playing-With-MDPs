import environment
import mdp_algorithms
import aux_funcs
import itertools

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

    works = [w0, w1, w2]
    actions = [w0, w1, w2]

    states = aux_funcs.state_collection_creator(works)

    return actions, states, works


def apply_test(actions, states, works):
    log_test(actions, states, works)
    optimal_policy, state_values = mdp_algorithms.value_iteration(0.9, 1, actions, states, works, environment.transfunc_LW)
    print("-----------")
    print("Política ótima por estado:")
    print("-----------")
    for policy_index, policy in enumerate(optimal_policy):
        print("[",policy_index,"] ->", policy)

    print("-----------")
    print("Valor de cada estado:")
    print("-----------")
    for value_index, value in enumerate(state_values):
        print("[",value_index,"] ->", value)


def check_rows(states, actions, work_list, transfunc_LW, tol=1e-9):
    bad = []
    for si, s in enumerate(states):
        for ai, a in enumerate(actions):
            total = sum(transfunc_LW(t, s, work_list, a) for t in states)
            if abs(total - 1) > tol:
                bad.append((si, ai, round(total, 4)))
    return bad


actions, states, works = two_work_test()
print(states)
apply_test(actions, states, works)
