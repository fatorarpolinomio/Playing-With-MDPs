"""
Visualização da convergência de Value Iteration e Policy Iteration.

Todas as funções recebem o `history` gravado pelos algoritmos de
mdp_algorithms.py (lista de dicts com as chaves "sweep", "phase", "V",
"policy" e "delta"). Veja DOCUMENTACAO.md para detalhes.
"""
from __future__ import annotations

import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

_PHASE_NAMES = {
    "value_iteration": "Value Iteration",
    "eval": "Avaliação da política",
    "improve": "Melhoria da política",
}


# ----------------------------------------------------------------------
# Auxiliares
# ----------------------------------------------------------------------
def _check(history):
    if not history:
        raise ValueError("Histórico vazio: passe `history=[]` ao algoritmo antes de plotar.")


def _stack(history, key):
    return np.array([h[key] for h in history])


def _sweeps(history):
    return np.array([h["sweep"] for h in history])


def _get_ax(ax, figsize=(9, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _finish(fig, show):
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def _n_actions(policies, actions):
    return len(actions) if actions is not None else int(policies.max()) + 1


def _colors(n):
    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    return [cmap(i % cmap.N) for i in range(n)]


def _action_names(n, action_labels):
    if action_labels is not None:
        return list(action_labels)
    return [f"Ação {i}" for i in range(n)]


def _state_name(i, state_labels):
    return state_labels[i] if state_labels is not None else f"Estado {i}"


# ----------------------------------------------------------------------
# 1) Valores de estado ao longo das varreduras
# ----------------------------------------------------------------------
def plot_value_convergence(history, state_labels=None, max_states=12,
                           states_to_plot=None, ax=None, show=True):
    """Uma curva V(s) por estado. Com muitos estados, mostra uma amostra
    espalhada pelo intervalo de valores finais (ou os índices em `states_to_plot`)."""
    _check(history)
    V = _stack(history, "V")
    x = _sweeps(history)
    n = V.shape[1]

    if states_to_plot is not None:
        idx = list(states_to_plot)
    elif n > max_states:
        order = np.argsort(V[-1])
        pick = np.linspace(0, n - 1, max_states).round().astype(int)
        idx = sorted(set(order[pick].tolist()))
    else:
        idx = list(range(n))
    idx = sorted(idx, key=lambda i: V[-1, i])   # cores seguem o valor final

    fig, ax = _get_ax(ax)
    colors = plt.cm.viridis(np.linspace(0, 0.95, len(idx)))
    marker = "o" if len(x) <= 30 else None
    for c, i in zip(colors, idx):
        ax.plot(x, V[:, i], color=c, lw=1.6, marker=marker, ms=3,
                label=_state_name(i, state_labels))

    sub = f" ({len(idx)} de {n} estados)" if len(idx) < n else ""
    ax.set_title("Convergência dos valores de estado" + sub)
    ax.set_xlabel("Varredura")
    ax.set_ylabel("V(s)")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    return _finish(fig, show)


# ----------------------------------------------------------------------
# 2) Δ por varredura
# ----------------------------------------------------------------------
def plot_delta(history, threshold=None, ax=None, show=True):
    """Δ (maior variação de V numa varredura) em escala log, com a linha de θ."""
    _check(history)
    d = _stack(history, "delta")
    x = _sweeps(history)
    ok = np.isfinite(d)

    fig, ax = _get_ax(ax)
    ax.semilogy(x[ok], np.maximum(d[ok], 1e-16), color="tab:blue", lw=1.6,
                marker="o" if ok.sum() <= 40 else None, ms=3, label="Δ")
    if threshold is not None:
        ax.axhline(threshold, color="tab:red", ls="--", label=f"θ = {threshold:g}")
    ax.set_title("Variação máxima Δ por varredura")
    ax.set_xlabel("Varredura")
    ax.set_ylabel("Δ (escala log)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    return _finish(fig, show)


# ----------------------------------------------------------------------
# 3) Evolução da política (mapa de calor estados x varreduras)
# ----------------------------------------------------------------------
def plot_policy_evolution(history, actions=None, action_labels=None, ax=None, show=True):
    """Cada célula é a ação escolhida no estado (linha) naquela varredura (coluna)."""
    _check(history)
    P = _stack(history, "policy").T          # (estados, varreduras)
    x = _sweeps(history)
    n_states, n_sweeps = P.shape
    n_act = _n_actions(P, actions)
    colors = _colors(n_act)
    names = _action_names(n_act, action_labels)

    fig, ax = _get_ax(ax, figsize=(10, max(4, min(10, 0.25 * n_states + 2))))
    ax.imshow(P, aspect="auto", interpolation="nearest",
              cmap=ListedColormap(colors), vmin=-0.5, vmax=n_act - 0.5,
              extent=(x[0] - 0.5, x[-1] + 0.5, n_states - 0.5, -0.5))

    changes = np.where((P[:, 1:] != P[:, :-1]).any(axis=0))[0]
    if len(changes):
        stable_from = x[changes[-1] + 1]
        ax.axvline(stable_from - 0.5, color="black", ls="--", lw=1)
        sub = f" — política estável desde a varredura {stable_from}"
    else:
        sub = " — política constante"

    used = np.unique(P)
    ax.legend(handles=[Patch(color=colors[a], label=names[a]) for a in used],
              loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.set_title("Evolução da política" + sub)
    ax.set_xlabel("Varredura")
    ax.set_ylabel("Estado")
    if n_states <= 40:
        ax.set_yticks(range(n_states))
        ax.tick_params(axis="y", labelsize=7)
    return _finish(fig, show)


# ----------------------------------------------------------------------
# 4) Animação: valores (barras) + política (cor)
# ----------------------------------------------------------------------
def animate_convergence(history, actions=None, action_labels=None, save_path=None,
                        interval=400, max_frames=150, show=True):
    """Barras de V(s) por estado, coloridas pela ação da política atual.
    Retorna o FuncAnimation (mantenha uma referência). `save_path` salva um GIF."""
    _check(history)
    V = _stack(history, "V")
    P = _stack(history, "policy")
    T, n = V.shape
    n_act = _n_actions(P, actions)
    colors = _colors(n_act)
    names = _action_names(n_act, action_labels)

    step = max(1, math.ceil(T / max_frames))
    frames = sorted(set(range(0, T, step)) | {T - 1})

    lo = min(0.0, float(V.min()))
    hi = float(V.max())
    hi = hi + 0.1 * (hi - lo if hi > lo else 1.0)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(n), V[0], color=[colors[a] for a in P[0]])
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Estado")
    ax.set_ylabel("V(s)")
    ax.grid(alpha=0.3, axis="y")
    if n <= 40:
        ax.set_xticks(range(n))
        ax.tick_params(axis="x", labelsize=7)
    ax.legend(handles=[Patch(color=colors[a], label=names[a]) for a in np.unique(P)],
              loc="upper left", fontsize=8, title="Ação da política")
    title = ax.set_title("")

    def update(t):
        for b, v, a in zip(bars, V[t], P[t]):
            b.set_height(v)
            b.set_color(colors[a])
        d = history[t]["delta"]
        d_txt = f"{d:.2e}" if np.isfinite(d) else "—"
        title.set_text(f"{_PHASE_NAMES.get(history[t]['phase'], history[t]['phase'])}"
                       f" — varredura {history[t]['sweep']}  |  Δ = {d_txt}")
        return list(bars)

    anim = FuncAnimation(fig, update, frames=frames, interval=interval,
                         blit=False, repeat=False)
    fig.tight_layout()
    if save_path:
        anim.save(save_path, writer=PillowWriter(fps=max(1, round(1000 / interval))))
    if show:
        plt.show()
    return anim


# ----------------------------------------------------------------------
# 5) Value Iteration x Policy Iteration
# ----------------------------------------------------------------------
def plot_vi_vs_pi(hist_vi, hist_pi, ax=None, show=True):
    """Erro máx |V - V*| por varredura. V* = valor final do Value Iteration
    (por isso o último ponto do VI não é desenhado).
    No PI, cada varredura de avaliação ou de melhoria conta como uma varredura."""
    _check(hist_vi)
    _check(hist_pi)
    v_star = hist_vi[-1]["V"]

    def err(h):
        return np.maximum(np.max(np.abs(_stack(h, "V") - v_star), axis=1), 1e-16)

    fig, ax = _get_ax(ax)
    # o último ponto do VI é o próprio V* (erro 0 por definição): fica de fora
    ax.semilogy(_sweeps(hist_vi)[:-1], err(hist_vi)[:-1], color="tab:blue", lw=1.6,
                label="Value Iteration")
    x_pi, e_pi = _sweeps(hist_pi), err(hist_pi)
    ax.semilogy(x_pi, e_pi, color="tab:orange", lw=1.6, label="Policy Iteration")
    imp = np.array([h["phase"] == "improve" for h in hist_pi])
    ax.semilogy(x_pi[imp], e_pi[imp], "o", mfc="none", color="tab:orange",
                label="PI: fim da melhoria de política")
    ax.set_title("Erro em relação a V*: Value Iteration × Policy Iteration")
    ax.set_xlabel("Varreduras sobre o espaço de estados")
    ax.set_ylabel("max |V − V*| (escala log)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    return _finish(fig, show)


# ----------------------------------------------------------------------
# Atalho
# ----------------------------------------------------------------------
def show_all(history, threshold=None, actions=None, action_labels=None,
             state_labels=None, animate=True, save_dir=None, show=True):
    """Gera os gráficos 1-4 para um histórico. Retorna um dict com figuras/animação
    (mantenha a referência enquanto a janela estiver aberta)."""
    out = {
        "values": plot_value_convergence(history, state_labels=state_labels, show=False),
        "delta": plot_delta(history, threshold=threshold, show=False),
        "policy": plot_policy_evolution(history, actions, action_labels, show=False),
    }
    gif = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        gif = os.path.join(save_dir, "convergencia.gif")
    if animate:
        out["animation"] = animate_convergence(history, actions, action_labels,
                                               save_path=gif, show=False)
    if save_dir:
        out["values"].savefig(os.path.join(save_dir, "valores.png"), dpi=130)
        out["delta"].savefig(os.path.join(save_dir, "delta.png"), dpi=130)
        out["policy"].savefig(os.path.join(save_dir, "politica.png"), dpi=130)
    if show:
        plt.show()
    return out
