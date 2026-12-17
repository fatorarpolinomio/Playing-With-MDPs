"""
Interface gráfica interativa (matplotlib) para acompanhar, de forma animada, a
convergência de Value Iteration e Policy Iteration.

Uso:
    import ui
    ui.launch_ui({"Value Iteration": hist_vi, "Policy Iteration": hist_pi},
                 threshold=1e-6, actions=actions)

Cada `history` é a lista gravada por mdp_algorithms.py (veja DOCUMENTACAO.md).

Atalhos: espaço = play/pause | ← → = voltar/avançar 1 varredura | Home/End = início/fim.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.widgets import Button, RadioButtons, Slider

import visuals as vz

_TICK_MS = 40


class ConvergenceUI:
    def __init__(self, histories, threshold=None, actions=None, action_labels=None,
                 state_labels=None, max_states=12, speed=10, autoplay=True):
        if not histories:
            raise ValueError("Passe ao menos um histórico.")
        for name, h in histories.items():
            vz._check(h)
        self.histories = dict(histories)
        self.names = list(self.histories)
        self.threshold = threshold
        self.state_labels = state_labels
        self.max_states = max_states
        self.speed = float(speed)          # varreduras por segundo
        self._acc = 0.0
        self._playing = False
        self.t = 0

        # cores/rótulos de ação consistentes entre os algoritmos
        pmax = max(int(np.max(vz._stack(h, "policy"))) for h in self.histories.values())
        self.n_act = len(actions) if actions is not None else pmax + 1
        self.colors = vz._colors(self.n_act)
        self.act_names = vz._action_names(self.n_act, action_labels)

        # ---------- janela e eixos ----------
        # keymaps padrão do matplotlib que conflitam com os atalhos da UI
        for key in ("keymap.back", "keymap.forward"):
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("left", "right")]

        self.fig = plt.figure(figsize=(14, 8.8))
        try:
            self.fig.canvas.manager.set_window_title("Convergência: Value Iteration / Policy Iteration")
        except Exception:
            pass
        gs = self.fig.add_gridspec(2, 2, left=0.06, right=0.975, top=0.90, bottom=0.25,
                                   hspace=0.38, wspace=0.18)
        self.ax_bar = self.fig.add_subplot(gs[0, 0])
        self.ax_val = self.fig.add_subplot(gs[0, 1])
        self.ax_del = self.fig.add_subplot(gs[1, 0])
        self.ax_pol = self.fig.add_subplot(gs[1, 1])
        self.title = self.fig.suptitle("", fontsize=12, y=0.985)

        # ---------- controles ----------
        self.slider = Slider(self.fig.add_axes([0.20, 0.155, 0.74, 0.03]), "Varredura",
                             1, 2, valinit=1, valstep=1)
        self.slider.on_changed(self._on_slider)

        labels = ["|<", "<", "Play", ">", ">|"]
        callbacks = [self._go_start, self._step_back, self._toggle_play,
                     self._step_forward, self._go_end]
        self.buttons = []
        for i, (lab, cb) in enumerate(zip(labels, callbacks)):
            w = 0.10 if lab == "Play" else 0.06
            x = 0.20 + i * 0.075 + (0.04 if i > 2 else 0)
            b = Button(self.fig.add_axes([x, 0.07, w, 0.055]), lab)
            b.on_clicked(lambda _e, cb=cb: cb())
            self.buttons.append(b)
        self.btn_play = self.buttons[2]

        self.speed_slider = Slider(self.fig.add_axes([0.66, 0.085, 0.28, 0.03]),
                                   "Velocidade\n(varreduras/s)", 1, 60,
                                   valinit=self.speed, valstep=1)
        self.speed_slider.on_changed(lambda v: setattr(self, "speed", float(v)))

        ax_radio = self.fig.add_axes([0.01, 0.03, 0.14, 0.09])
        ax_radio.set_title("Algoritmo", fontsize=9)
        self.radio = RadioButtons(ax_radio, self.names, active=0)
        self.radio.on_clicked(self._on_algorithm)
        if len(self.names) == 1:
            ax_radio.set_visible(False)

        self.fig.text(0.20, 0.025, "Atalhos: espaço = play/pause   ← → = passo   Home/End = início/fim",
                      fontsize=8, color="gray")

        self.timer = self.fig.canvas.new_timer(interval=_TICK_MS)
        self.timer.add_callback(self._tick)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        self._load(self.names[0])
        if autoplay:
            self.play()

    # ------------------------------------------------------------------
    # carga/construção dos painéis para um algoritmo
    # ------------------------------------------------------------------
    def _load(self, name):
        self.name = name
        h = self.histories[name]
        self.hist = h
        self.V = vz._stack(h, "V")                  # (T, n)
        self.P = vz._stack(h, "policy")             # (T, n)
        self.D = vz._stack(h, "delta")              # (T,)
        self.x = vz._sweeps(h)
        self.T, self.n = self.V.shape

        for ax in (self.ax_bar, self.ax_val, self.ax_del, self.ax_pol):
            ax.clear()
        self._build_bars()
        self._build_values()
        self._build_delta()
        self._build_policy()

        sl = self.slider
        sl.valmin, sl.valmax = 1, max(self.T, 1.001)
        sl.ax.set_xlim(sl.valmin, sl.valmax)
        self.t = 0
        sl.set_val(1)          # dispara _on_slider -> _render(0)
        self._render(0)

    def _build_bars(self):
        ax = self.ax_bar
        lo = min(0.0, float(self.V.min()))
        hi = float(self.V.max())
        hi += 0.22 * (hi - lo if hi > lo else 1.0)
        self.bars = ax.bar(range(self.n), self.V[0], color=[self.colors[a] for a in self.P[0]])
        ax.set_ylim(lo, hi)
        ax.set_title("Valor de cada estado (cor = ação da política)", fontsize=10)
        ax.set_xlabel("Estado")
        ax.set_ylabel("V(s)")
        ax.grid(alpha=0.3, axis="y")
        if self.n <= 40:
            ax.set_xticks(range(self.n))
            ax.tick_params(axis="x", labelsize=6)
        used = np.unique(self.P)
        ax.legend(handles=[Patch(color=self.colors[a], label=self.act_names[a]) for a in used],
                  loc="upper center", fontsize=7, ncol=min(4, len(used)))

    def _build_values(self):
        ax = self.ax_val
        V = self.V
        if self.n > self.max_states:
            order = np.argsort(V[-1])
            pick = np.linspace(0, self.n - 1, self.max_states).round().astype(int)
            idx = sorted(set(order[pick].tolist()))
        else:
            idx = list(range(self.n))
        self.val_idx = sorted(idx, key=lambda i: V[-1, i])
        cols = plt.cm.viridis(np.linspace(0, 0.95, len(self.val_idx)))
        self.val_lines = []
        for c, i in zip(cols, self.val_idx):
            (ln,) = ax.plot([], [], color=c, lw=1.5,
                            label=vz._state_name(i, self.state_labels))
            self.val_lines.append(ln)
        lo, hi = float(V[:, self.val_idx].min()), float(V[:, self.val_idx].max())
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        ax.set_xlim(1, max(self.T, 2))
        ax.set_ylim(lo - pad, hi + pad)
        self.val_cursor = ax.axvline(1, color="black", lw=0.8, ls=":")
        sub = f" ({len(self.val_idx)} de {self.n} estados)" if len(self.val_idx) < self.n else ""
        ax.set_title("Convergência de V(s)" + sub, fontsize=10)
        ax.set_xlabel("Varredura")
        ax.set_ylabel("V(s)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=6, ncol=3)

    def _build_delta(self):
        ax = self.ax_del
        ax.set_ylim(1e-12, 1.0)
        ax.set_yscale("log")
        (self.del_line,) = ax.plot([], [], color="tab:blue", lw=1.5, marker=".", ms=4)
        fin = self.D[np.isfinite(self.D) & (self.D > 0)]
        lo = fin.min() if fin.size else 1e-12
        hi = fin.max() if fin.size else 1.0
        if self.threshold is not None:
            ax.axhline(self.threshold, color="tab:red", ls="--", lw=1,
                       label=f"θ = {self.threshold:g}")
            lo = min(lo, self.threshold)
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlim(1, max(self.T, 2))
        ax.set_ylim(lo / 3, hi * 3)
        ax.set_title("Δ por varredura (escala log)", fontsize=10)
        ax.set_xlabel("Varredura")
        ax.set_ylabel("Δ")
        ax.grid(alpha=0.3, which="both")

    def _build_policy(self):
        ax = self.ax_pol
        cmap = ListedColormap(self.colors).with_extremes(bad="#e6e6e6")
        self.pol_img = ax.imshow(np.ma.masked_all((self.n, self.T)), aspect="auto",
                                 interpolation="nearest", cmap=cmap,
                                 vmin=-0.5, vmax=self.n_act - 0.5,
                                 extent=(0.5, self.T + 0.5, self.n - 0.5, -0.5))
        self.pol_cursor = ax.axvline(1, color="black", lw=0.8, ls=":")
        ax.set_title("Política por estado ao longo das varreduras", fontsize=10)
        ax.set_xlabel("Varredura")
        ax.set_ylabel("Estado")
        if self.n <= 40:
            ax.set_yticks(range(self.n))
            ax.tick_params(axis="y", labelsize=6)

    # ------------------------------------------------------------------
    # renderização de um quadro
    # ------------------------------------------------------------------
    def _render(self, t):
        t = int(np.clip(t, 0, self.T - 1))
        self.t = t
        x = self.x

        for b, v, a in zip(self.bars, self.V[t], self.P[t]):
            b.set_height(v)
            b.set_color(self.colors[a])

        for ln, i in zip(self.val_lines, self.val_idx):
            ln.set_data(x[: t + 1], self.V[: t + 1, i])
        self.val_cursor.set_xdata([x[t], x[t]])

        self.del_line.set_data(x[: t + 1], self.D[: t + 1])

        mask = np.broadcast_to(np.arange(self.T)[None, :] > t, (self.n, self.T))
        self.pol_img.set_data(np.ma.masked_array(self.P.T, mask=mask))
        self.pol_cursor.set_xdata([x[t], x[t]])

        rec = self.hist[t]
        d = rec["delta"]
        d_txt = f"{d:.2e}" if np.isfinite(d) else "—"
        changed = int((self.P[t] != self.P[t - 1]).sum()) if t > 0 else 0
        phase = vz._PHASE_NAMES.get(rec["phase"], rec["phase"])
        head = self.name if phase == self.name else f"{self.name} — {phase}"
        self.title.set_text(
            f"{head}"
            f"  |  varredura {rec['sweep']} de {self.T}  |  Δ = {d_txt}"
            f"  |  ações alteradas: {changed}"
        )
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # callbacks
    # ------------------------------------------------------------------
    def set_frame(self, t):
        t = int(np.clip(t, 0, self.T - 1))
        self.slider.set_val(t + 1)          # o callback faz o render

    def _on_slider(self, val):
        self._render(int(round(val)) - 1)

    def _on_algorithm(self, label):
        self.pause()
        self._load(label)

    def _go_start(self):
        self.pause()
        self.set_frame(0)

    def _go_end(self):
        self.pause()
        self.set_frame(self.T - 1)

    def _step_back(self):
        self.pause()
        self.set_frame(self.t - 1)

    def _step_forward(self):
        self.pause()
        self.set_frame(self.t + 1)

    def _toggle_play(self):
        self.pause() if self._playing else self.play()

    def play(self):
        if self.t >= self.T - 1:
            self.set_frame(0)
        self._playing = True
        self._acc = 0.0
        self.btn_play.label.set_text("Pause")
        self.timer.start()
        self.fig.canvas.draw_idle()

    def pause(self):
        self._playing = False
        self.timer.stop()
        self.btn_play.label.set_text("Play")
        self.fig.canvas.draw_idle()

    def _tick(self):
        if not self._playing:
            return
        self._acc += self.speed * _TICK_MS / 1000.0
        k = int(self._acc)
        if k:
            self._acc -= k
            self.set_frame(self.t + k)
            if self.t >= self.T - 1:
                self.pause()

    def _on_key(self, event):
        actions = {" ": self._toggle_play, "left": self._step_back, "right": self._step_forward,
                   "home": self._go_start, "end": self._go_end}
        if event.key in actions:
            actions[event.key]()

    def show(self):
        plt.show()


def launch_ui(histories, threshold=None, actions=None, action_labels=None,
              state_labels=None, speed=10, autoplay=True, block=True):
    """Abre a janela interativa. `histories` é um dict {nome: history}.
    Retorna o objeto da UI (mantenha a referência se block=False)."""
    gui = ConvergenceUI(histories, threshold=threshold, actions=actions,
                        action_labels=action_labels, state_labels=state_labels,
                        speed=speed, autoplay=autoplay)
    if block:
        plt.show()
    return gui
