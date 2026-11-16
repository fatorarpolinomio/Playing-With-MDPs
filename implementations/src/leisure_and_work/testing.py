import environment
import mdp_algorithms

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

def apply_one_work_test():
    actions, states, works = one_work_test()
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

apply_one_work_test()
