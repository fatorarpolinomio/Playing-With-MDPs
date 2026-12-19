"""
Interface gráfica interativa (matplotlib) para acompanhar, de forma animada, a
convergência de Value Iteration e Policy Iteration.

Uso:
    import ui
    model = ui.describe_model(states, works, actions)   # rótulos do seu modelo
    ui.launch_ui({"Value Iteration": hist_vi, "Policy Iteration": hist_pi},
                 threshold=1e-6, actions=actions, **model)

Cada `history` é a lista gravada por mdp_algorithms.py (veja DOCUMENTACAO.md).

Atalhos: espaço = play/pause | ← → = voltar/avançar 1 varredura | Home/End = início/fim.
Passe o mouse sobre as barras ou sobre o mapa de política para ver detalhes.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.widgets import Button, Slider

import visuals as vz

# ----------------------------------------------------------------------
# Tema
# ----------------------------------------------------------------------
BG = "#EEF0F4"        # fundo da janela
CARD = "#FFFFFF"      # cartões
EDGE = "#DDE1E8"      # bordas suaves
INK = "#1F2937"       # texto principal
MUTED = "#6B7280"     # texto secundário
GRID = "#E8EBF0"
ACCENT = "#3B6FD4"
ACCENT_DARK = "#2C57AD"
NEUTRAL = "#CFD5DE"   # estados em que a ação é irrelevante
FUTURE = "#F1F3F6"    # varreduras ainda não reveladas
OK = "#2E9E6B"
WARN = "#D9822B"
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2",
           "#B279A2", "#EECA3B", "#9D755D", "#BAB0AC", "#FF9DA6"]

_TICK_MS = 40


# ----------------------------------------------------------------------
# Rótulos do modelo (trabalhos / ócio)
# ----------------------------------------------------------------------
def describe_model(states, works, actions=None):
    """Gera rótulos legíveis para o modelo de trabalhos.

    Estado = [trabalho_atual, trabalhos_disponíveis]; ação = trabalho escolhido
    (o primeiro de `works` é o trabalho nulo = ócio). Retorna um dict para ser
    repassado a `launch_ui(**model)`:
      state_labels   rótulos curtos        ("s5 · W1 · {2,3}")
      state_details  rótulos longos        (dicas ao passar o mouse)
      action_labels  "Ócio", "Aceitar W1 (R=2)", ...
      neutral_states estados ocupados: a ação não altera a transição (cinza)
      state_groups   [(início, fim, nome)] agrupando por trabalho atual
    """
    null = works[0]
    acts = actions if actions is not None else works

    def widx(w):
        try:
            return works.index(w)
        except ValueError:
            return -1

    labels, details, neutral, groups = [], [], [], []
    for i, s in enumerate(states):
        busy = s[0] != null
        cur = widx(s[0])
        avail = sorted(widx(w) for w in s[1] if w != null)
        av = "{" + ",".join(f"W{k}" for k in avail) + "}" if avail else "{ }"
        who = f"W{cur}" if busy else "ócio"
        labels.append(f"s{i} · {who} · {av.replace('W', '')}")
        details.append(f"Estado {i}: {'executando ' + who if busy else 'ocioso'}, disponíveis {av}")
        if busy:
            neutral.append(i)
        name = f"Em W{cur}" if busy else "Ocioso"
        if groups and groups[-1][2] == name:
            groups[-1] = (groups[-1][0], i + 1, name)
        else:
            groups.append((i, i + 1, name))

    action_labels = []
    for i, a in enumerate(acts):
        if i == 0:
            action_labels.append("Ócio")
        else:
            try:
                action_labels.append(f"Aceitar W{i} (R={a[1]:g})")
            except Exception:
                action_labels.append(f"Aceitar W{i}")

    return {"state_labels": labels, "state_details": details,
            "action_labels": action_labels, "neutral_states": neutral,
            "state_groups": groups}


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
class ConvergenceUI:
    W, H = 13.6, 7.6   # polegadas

    def __init__(self, histories, threshold=None, actions=None, action_labels=None,
                 state_labels=None, state_details=None, neutral_states=None,
                 state_groups=None, max_states=12, speed=10, autoplay=True,
                 show_toolbar=False):
        if not histories:
            raise ValueError("Passe ao menos um histórico.")
        for h in histories.values():
            vz._check(h)
        self.histories = dict(histories)
        self.names = list(self.histories)
        self.threshold = threshold
        self.state_labels = state_labels
        self.state_details = state_details
        self.groups = list(state_groups) if state_groups else None
        self.max_states = max_states
        self.speed = float(speed)          # varreduras por segundo
        self._acc = 0.0
        self._playing = False
        self._tip_key = None
        self.t = 0

        n_states = {h[0]["V"].shape[0] for h in self.histories.values()}
        if len(n_states) != 1:
            raise ValueError("Os históricos têm números de estados diferentes.")
        self.n = n_states.pop()
        self.neutral = np.zeros(self.n, dtype=bool)
        if neutral_states is not None and len(neutral_states):
            self.neutral[list(neutral_states)] = True

        pmax = max(int(np.max(vz._stack(h, "policy"))) for h in self.histories.values())
        self.n_act = len(actions) if actions is not None else pmax + 1
        self.colors = [PALETTE[i % len(PALETTE)] for i in range(self.n_act)]
        self.act_names = vz._action_names(self.n_act, action_labels)

        # teclas padrão do matplotlib que conflitam com os atalhos
        for key in ("keymap.back", "keymap.forward"):
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("left", "right")]

        with plt.rc_context({"toolbar": "toolbar2" if show_toolbar else "None"}):
            self.fig = plt.figure(figsize=(self.W, self.H), facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("Convergência: Value Iteration / Policy Iteration")
        except Exception:
            pass

        self._build_frame()
        self._build_controls()

        self.timer = self.fig.canvas.new_timer(interval=_TICK_MS)
        self.timer.add_callback(self._tick)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_move)

        self._load(self.names[0])
        if autoplay:
            self.play()

    # ------------------------------------------------------------------
    # moldura: fundo, cartões, cabeçalho, eixos
    # ------------------------------------------------------------------
    def _fx(self, f):
        return f * self.W

    def _fy(self, f):
        return f * self.H

    def _card(self, x0, y0, x1, y1):
        self.bg.add_patch(FancyBboxPatch(
            (self._fx(x0), self._fy(y0)), self._fx(x1 - x0), self._fy(y1 - y0),
            boxstyle="round,pad=0,rounding_size=0.12", fc=CARD, ec=EDGE, lw=1.0, zorder=1))

    def _text(self, fx, fy, s, **kw):
        kw.setdefault("va", "center")
        kw.setdefault("zorder", 3)
        return self.bg.text(self._fx(fx), self._fy(fy), s, **kw)

    def _build_frame(self):
        fig = self.fig
        self.bg = fig.add_axes([0, 0, 1, 1], zorder=-5)
        self.bg.set_xlim(0, self.W)
        self.bg.set_ylim(0, self.H)
        self.bg.axis("off")

        gs = fig.add_gridspec(2, 2, left=0.065, right=0.885, top=0.835, bottom=0.255,
                              wspace=0.20, hspace=0.60)
        self.ax_bar = fig.add_subplot(gs[0, 0])
        self.ax_val = fig.add_subplot(gs[0, 1])
        self.ax_del = fig.add_subplot(gs[1, 0])
        self.ax_pol = fig.add_subplot(gs[1, 1])

        for ax in (self.ax_bar, self.ax_val, self.ax_del, self.ax_pol):
            p = ax.get_position()
            right_col = p.x0 > 0.5
            self._card(p.x0 - 0.050, p.y0 - 0.075,
                       0.985 if right_col else p.x1 + 0.012, p.y1 + 0.050)

        # cabeçalho
        self.h_title = self._text(0.035, 0.950, "", fontsize=20, fontweight="bold", color=INK)
        self.h_sub = self._text(0.035, 0.912, "", fontsize=10, color=MUTED)
        chip_w, gap = 0.112, 0.008
        x_start = 0.985 - 4 * chip_w - 3 * gap
        self.chips = {}
        for k, (key, cap) in enumerate([("sweep", "VARREDURA"), ("delta", "Δ  (MAIOR VARIAÇÃO)"),
                                        ("changed", "AÇÕES ALTERADAS"), ("policy", "POLÍTICA")]):
            x0 = x_start + k * (chip_w + gap)
            self._card(x0, 0.895, x0 + chip_w, 0.975)
            self._text(x0 + 0.010, 0.952, cap, fontsize=6.8, color=MUTED, fontweight="bold")
            self.chips[key] = self._text(x0 + 0.010, 0.918, "", fontsize=13, fontweight="bold", color=INK)

        # cartão dos controles
        self._card(0.015, 0.020, 0.985, 0.175)

    # ------------------------------------------------------------------
    # controles
    # ------------------------------------------------------------------
    def _make_slider(self, rect, vmin, vmax, vinit, fmt=None):
        ax = self.fig.add_axes(rect)
        kw = dict(valstep=1, color=ACCENT, track_color="#DCE1E9",
                  handle_style={"facecolor": "white", "edgecolor": ACCENT, "size": 13})
        if fmt:
            kw["valfmt"] = fmt
        try:
            sl = Slider(ax, "", vmin, vmax, valinit=vinit, initcolor="none", **kw)
        except TypeError:                       # matplotlib antigo
            kw.pop("track_color", None)
            kw.pop("handle_style", None)
            sl = Slider(ax, "", vmin, vmax, valinit=vinit, **kw)
        sl.label.set_visible(False)
        sl.valtext.set_color(INK)
        sl.valtext.set_fontsize(9)
        return sl

    @staticmethod
    def _draw_icon(ax, kind, fc):
        t = ax.transAxes
        kw = dict(transform=t, fc=fc, ec="none")
        parts = []
        if kind == "play":
            parts.append(Polygon([(0.37, 0.24), (0.37, 0.76), (0.76, 0.5)], **kw))
        elif kind == "pause":
            parts += [Rectangle((0.30, 0.25), 0.15, 0.50, **kw), Rectangle((0.55, 0.25), 0.15, 0.50, **kw)]
        elif kind == "fwd":
            parts.append(Polygon([(0.34, 0.27), (0.34, 0.73), (0.68, 0.5)], **kw))
        elif kind == "back":
            parts.append(Polygon([(0.66, 0.27), (0.66, 0.73), (0.32, 0.5)], **kw))
        elif kind == "end":
            parts += [Polygon([(0.26, 0.27), (0.26, 0.73), (0.60, 0.5)], **kw),
                      Rectangle((0.64, 0.27), 0.09, 0.46, **kw)]
        elif kind == "start":
            parts += [Polygon([(0.74, 0.27), (0.74, 0.73), (0.40, 0.5)], **kw),
                      Rectangle((0.27, 0.27), 0.09, 0.46, **kw)]
        for p in parts:
            ax.add_patch(p)
        return parts

    def _icon_button(self, rect, kinds, primary, callback):
        ax = self.fig.add_axes(rect)
        btn = Button(ax, "", color=ACCENT if primary else "#F3F4F6",
                     hovercolor=ACCENT_DARK if primary else "#E3E7EE")
        for sp in ax.spines.values():
            sp.set_edgecolor(ACCENT if primary else EDGE)
        icons = {k: self._draw_icon(ax, k, "white" if primary else INK) for k in kinds}
        btn.on_clicked(lambda _e: callback())
        return btn, icons

    def _build_controls(self):
        # slider de varredura
        self._text(0.035, 0.133, "Varredura", fontsize=9, color=MUTED, fontweight="bold")
        self.slider = self._make_slider([0.115, 0.122, 0.755, 0.022], 1, 2, 1)
        self.slider.on_changed(self._on_slider)

        # transporte
        y, h = 0.052, 0.056
        specs = [("start", self._go_start, 0.032, False), ("back", self._step_back, 0.032, False),
                 (("play", "pause"), self._toggle_play, 0.052, True),
                 ("fwd", self._step_forward, 0.032, False), ("end", self._go_end, 0.032, False)]
        x = 0.035
        self.buttons = []
        for kinds, cb, w, primary in specs:
            kinds = kinds if isinstance(kinds, tuple) else (kinds,)
            btn, icons = self._icon_button([x, y, w, h], kinds, primary, cb)
            self.buttons.append(btn)
            if primary:
                self.play_icons = icons
            x += w + 0.006
        self._set_play_icon(False)

        # velocidade
        self._text(0.285, 0.080, "Velocidade", fontsize=9, color=MUTED, fontweight="bold")
        self.speed_slider = self._make_slider([0.355, 0.069, 0.160, 0.022], 1, 60, self.speed, "%d var/s")
        self.speed_slider.on_changed(lambda v: setattr(self, "speed", float(v)))

        # seletor segmentado de algoritmo
        self._text(0.600, 0.080, "Algoritmo", fontsize=9, color=MUTED, fontweight="bold")
        x0, x1 = 0.665, 0.960
        seg_w = (x1 - x0) / len(self.names)
        self.seg = {}
        for k, name in enumerate(self.names):
            ax = self.fig.add_axes([x0 + k * seg_w, y, seg_w - 0.004, h])
            b = Button(ax, name, color="#F3F4F6", hovercolor="#E3E7EE")
            b.label.set_fontsize(9)
            for sp in ax.spines.values():
                sp.set_edgecolor(EDGE)
            b.on_clicked(lambda _e, nm=name: self._on_algorithm(nm))
            self.seg[name] = b

        self._text(0.035, 0.0325, "Espaço: play/pause   ·   ← →: passo   ·   Home/End: início/fim"
                   "   ·   passe o mouse nas barras ou no mapa para ver detalhes",
                   fontsize=7.5, color=MUTED)

    def _style_segments(self):
        for name, b in self.seg.items():
            active = name == self.name
            b.color = ACCENT if active else "#F3F4F6"
            b.hovercolor = ACCENT if active else "#E3E7EE"
            b.ax.set_facecolor(b.color)
            b.label.set_color("white" if active else INK)
            b.label.set_fontweight("bold" if active else "normal")

    def _set_play_icon(self, playing):
        for p in self.play_icons["play"]:
            p.set_visible(not playing)
        for p in self.play_icons["pause"]:
            p.set_visible(playing)

    # ------------------------------------------------------------------
    # estilo dos eixos
    # ------------------------------------------------------------------
    @staticmethod
    def _style_axes(ax, title):
        ax.set_facecolor(CARD)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#C9CFD8")
        ax.tick_params(colors=MUTED, labelsize=8, length=3, color="#C9CFD8")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)

    def _color(self, action, state):
        return NEUTRAL if self.neutral[state] else self.colors[action]

    def _make_tip(self, ax):
        return ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
                           fontsize=8, color="white", va="bottom", ha="left",
                           bbox=dict(boxstyle="round,pad=0.4", fc=INK, ec="none", alpha=0.95),
                           zorder=20, annotation_clip=False, visible=False)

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
        self.T = self.V.shape[0]

        # ações só importam em estados não neutros
        live = ~self.neutral if (~self.neutral).any() else np.ones(self.n, dtype=bool)
        self.live = live
        self.used = np.unique(self.P[:, live])
        chg = (self.P[1:, live] != self.P[:-1, live]).any(axis=1)
        self.changed = np.concatenate([[0], (self.P[1:, live] != self.P[:-1, live]).sum(axis=1)])
        idx = np.where(chg)[0]
        self.stable_idx = int(idx[-1] + 1) if len(idx) else 0

        for ax in (self.ax_bar, self.ax_val, self.ax_del, self.ax_pol):
            ax.clear()
        self._build_bars()
        self._build_values()
        self._build_delta()
        self._build_policy()
        self.tip_bar = self._make_tip(self.ax_bar)
        self.tip_pol = self._make_tip(self.ax_pol)
        self._tip_key = None

        sl = self.slider
        sl.valmin, sl.valmax = 1, max(self.T, 1.001)
        sl.ax.set_xlim(sl.valmin, sl.valmax)
        self.t = 0
        self._style_segments()
        sl.set_val(1)          # dispara _on_slider -> _render(0)
        self._render(0)

    # --- barras ---------------------------------------------------------
    def _build_bars(self):
        ax = self.ax_bar
        self._style_axes(ax, "Valor de cada estado")
        lo = min(0.0, float(self.V.min()))
        hi = float(self.V.max())
        hi += 0.08 * (hi - lo if hi > lo else 1.0)
        if self.groups:
            for gi, (a, b, gname) in enumerate(self.groups):
                if gi % 2 == 0:
                    ax.axvspan(a - 0.5, b - 0.5, color="#F5F7FA", zorder=0, lw=0)
                ax.text((a + b - 1) / 2, -0.20, gname, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=8, color=MUTED, fontweight="bold")
        self.bars = ax.bar(range(self.n), self.V[0], width=0.78, zorder=3,
                           color=[self._color(a, i) for i, a in enumerate(self.P[0])])
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.7, self.n - 0.3)
        ax.set_ylabel("V(s)")
        ax.grid(False, axis="x")
        ax.set_xticks(range(0, self.n, 1 if self.n <= 40 else 4))
        ax.tick_params(axis="x", labelsize=6.5 if self.n > 24 else 8)

    # --- curvas ---------------------------------------------------------
    def _build_values(self):
        ax = self.ax_val
        V = self.V
        sub = ""
        if self.n > self.max_states:
            order = np.argsort(V[-1])
            pick = np.linspace(0, self.n - 1, self.max_states).round().astype(int)
            idx = sorted(set(order[pick].tolist()))
            sub = f"  ·  amostra de {len(idx)} dos {self.n} estados"
        else:
            idx = list(range(self.n))
        self._style_axes(ax, "Convergência de V(s)" + sub)
        self.val_idx = sorted(idx, key=lambda i: V[-1, i])
        cols = plt.cm.viridis(np.linspace(0.0, 0.88, len(self.val_idx)))
        self.val_lines = []
        for c, i in zip(cols, self.val_idx):
            (ln,) = ax.plot([], [], color=c, lw=1.9, solid_capstyle="round",
                            label=vz._state_name(i, self.state_labels))
            self.val_lines.append(ln)
        lo, hi = float(V[:, self.val_idx].min()), float(V[:, self.val_idx].max())
        pad = 0.06 * (hi - lo if hi > lo else 1.0)
        ax.set_xlim(1, max(self.T, 2))
        ax.set_ylim(lo - pad, hi + pad)
        self.val_cursor = ax.axvline(1, color=ACCENT, lw=1.0, ls=(0, (3, 3)), alpha=0.6)
        self.val_dots = ax.scatter(np.ones(len(cols)), np.zeros(len(cols)), c=cols, s=26,
                                   edgecolors="white", linewidths=0.9, zorder=5)
        ax.set_xlabel("Varredura")
        ax.set_ylabel("V(s)")
        ax.legend(handles=self.val_lines[::-1], loc="upper left", bbox_to_anchor=(1.015, 1.02),
                  frameon=False, fontsize=7.2, handlelength=1.4, labelspacing=0.5,
                  title="Estados (por V final)", title_fontsize=7.5, alignment="left")

    # --- Δ --------------------------------------------------------------
    def _build_delta(self):
        ax = self.ax_del
        self._style_axes(ax, "Δ por varredura")
        ax.set_ylim(1e-12, 1.0)
        ax.set_yscale("log")
        (self.del_line,) = ax.plot([], [], color=ACCENT, lw=1.8)
        self.del_ok = ax.scatter([], [], s=16, color=OK, zorder=4, label="Δ ≤ θ")
        self.del_dot = ax.scatter([], [], s=46, color=ACCENT, edgecolors="white",
                                  linewidths=1.2, zorder=6)
        fin = self.D[np.isfinite(self.D) & (self.D > 0)]
        lo = fin.min() if fin.size else 1e-12
        hi = fin.max() if fin.size else 1.0
        if self.threshold is not None:
            ax.axhline(self.threshold, color="#D64545", ls="--", lw=1.1, label=f"θ = {self.threshold:g}")
            lo = min(lo, self.threshold)
        ax.set_xlim(1, max(self.T, 2))
        ax.set_ylim(lo / 4, hi * 4)
        ax.set_xlabel("Varredura")
        ax.set_ylabel("Δ (escala log)")
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.grid(False, which="minor")
        ax.legend(loc="upper right", frameon=False, fontsize=8)

    # --- mapa de política -----------------------------------------------
    def _build_policy(self):
        ax = self.ax_pol
        self._style_axes(ax, "Política ao longo das varreduras")
        ax.grid(False)
        self.PD = self.P.copy()
        self.PD[:, self.neutral] = self.n_act            # categoria extra = neutro
        cmap = ListedColormap(self.colors + [NEUTRAL]).with_extremes(bad=FUTURE)
        self.pol_img = ax.imshow(np.ma.masked_all((self.n, self.T)), aspect="auto",
                                 interpolation="nearest", cmap=cmap, vmin=-0.5,
                                 vmax=self.n_act + 0.5,
                                 extent=(0.5, self.T + 0.5, self.n - 0.5, -0.5))
        self.pol_cursor = ax.axvline(1, color=INK, lw=1.0, ls=(0, (3, 3)), alpha=0.7)
        ax.set_xlabel("Varredura")
        if self.groups:
            for a, _b, _n in self.groups[1:]:
                ax.axhline(a - 0.5, color="white", lw=2.2)
            ax.set_yticks([(a + b - 1) / 2 for a, b, _ in self.groups])
            ax.set_yticklabels([g[2] for g in self.groups])
            ax.tick_params(axis="y", length=0, labelsize=8)
        else:
            ax.set_yticks(range(0, self.n, 1 if self.n <= 16 else 4))
            ax.set_ylabel("Estado")
        handles = [Patch(color=self.colors[a], label=self.act_names[a]) for a in self.used]
        if self.neutral.any():
            handles.append(Patch(color=NEUTRAL, label="Ocupado:\nação irrelevante"))
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.015, 1.02),
                  frameon=False, fontsize=7.5, handlelength=1.2, labelspacing=0.7,
                  title="Ação da política", title_fontsize=7.5, alignment="left")

    # ------------------------------------------------------------------
    # renderização de um quadro
    # ------------------------------------------------------------------
    def _render(self, t):
        t = int(np.clip(t, 0, self.T - 1))
        self.t = t
        x = self.x

        for i, (b, v, a) in enumerate(zip(self.bars, self.V[t], self.P[t])):
            b.set_height(v)
            b.set_color(self._color(a, i))

        for ln, i in zip(self.val_lines, self.val_idx):
            ln.set_data(x[: t + 1], self.V[: t + 1, i])
        self.val_cursor.set_xdata([x[t], x[t]])
        self.val_dots.set_offsets(np.column_stack([np.full(len(self.val_idx), x[t], dtype=float),
                                                   self.V[t, self.val_idx]]))

        self.del_line.set_data(x[: t + 1], self.D[: t + 1])
        d_now = self.D[t]
        self.del_dot.set_offsets(np.array([[x[t], d_now]]) if np.isfinite(d_now) and d_now > 0
                                 else np.empty((0, 2)))
        if self.threshold is not None:
            ok = np.where(np.isfinite(self.D[: t + 1]) & (self.D[: t + 1] <= self.threshold))[0]
            self.del_ok.set_offsets(np.column_stack([x[ok], self.D[ok]]) if len(ok) else np.empty((0, 2)))

        mask = np.broadcast_to(np.arange(self.T)[None, :] > t, (self.n, self.T))
        self.pol_img.set_data(np.ma.masked_array(self.PD.T, mask=mask))
        self.pol_cursor.set_xdata([x[t], x[t]])

        rec = self.hist[t]
        phase = vz._PHASE_NAMES.get(rec["phase"], rec["phase"])
        self.h_title.set_text(self.name)
        self.h_sub.set_text(f"Fase: {phase}")
        self.chips["sweep"].set_text(f"{rec['sweep']} / {self.T}")
        self.chips["delta"].set_text(f"{rec['delta']:.2e}" if np.isfinite(rec["delta"]) else "—")
        self.chips["changed"].set_text(str(int(self.changed[t])))
        stable = t >= self.stable_idx
        self.chips["policy"].set_text("estável" if stable else "em mudança")
        self.chips["policy"].set_color(OK if stable else WARN)
        self.slider.valtext.set_text(f"{rec['sweep']} / {self.T}")

        self._hide_tips()
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # dicas ao passar o mouse
    # ------------------------------------------------------------------
    def _hide_tips(self):
        self._tip_key = None
        for tip in (getattr(self, "tip_bar", None), getattr(self, "tip_pol", None)):
            if tip is not None:
                tip.set_visible(False)

    def _state_text(self, i):
        if self.state_details is not None:
            return self.state_details[i]
        return vz._state_name(i, self.state_labels)

    def _on_move(self, ev):
        key = tip = text = xy = None
        if ev.inaxes is self.ax_bar and ev.xdata is not None:
            i = int(round(ev.xdata))
            if 0 <= i < self.n:
                act = ("ação irrelevante (ocupado)" if self.neutral[i]
                       else f"ação: {self.act_names[self.P[self.t, i]]}")
                key, tip = ("bar", i), self.tip_bar
                text = f"{self._state_text(i)}\nV = {self.V[self.t, i]:.4f}\n{act}"
                xy = (i, self.V[self.t, i])
        elif ev.inaxes is self.ax_pol and ev.xdata is not None and ev.ydata is not None:
            i, s = int(round(ev.ydata)), int(round(ev.xdata))
            if 0 <= i < self.n and 1 <= s <= self.t + 1:
                act = ("ação irrelevante (ocupado)" if self.neutral[i]
                       else self.act_names[self.P[s - 1, i]])
                key, tip = ("pol", i, s), self.tip_pol
                text = f"{self._state_text(i)}\nvarredura {s}\n{act}"
                xy = (s, i)
        if key == self._tip_key:
            return
        self._hide_tips()
        self._tip_key = key
        if tip is not None:
            tip.set_text(text)
            tip.xy = xy
            right = ev.x > ev.inaxes.get_window_extent().x0 + 0.6 * ev.inaxes.get_window_extent().width
            tip.set_ha("right" if right else "left")
            tip.xyann = (-10, 10) if right else (10, 10)
            tip.set_visible(True)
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
        if label == self.name:
            return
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
        self._set_play_icon(True)
        self.timer.start()
        self.fig.canvas.draw_idle()

    def pause(self):
        self._playing = False
        self.timer.stop()
        self._set_play_icon(False)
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
              state_labels=None, state_details=None, neutral_states=None,
              state_groups=None, speed=10, autoplay=True, show_toolbar=False, block=True):
    """Abre a janela interativa. `histories` é um dict {nome: history}.
    Use `**ui.describe_model(states, works, actions)` para rótulos do seu modelo.
    Retorna o objeto da UI (mantenha a referência se block=False)."""
    gui = ConvergenceUI(histories, threshold=threshold, actions=actions,
                        action_labels=action_labels, state_labels=state_labels,
                        state_details=state_details, neutral_states=neutral_states,
                        state_groups=state_groups, speed=speed, autoplay=autoplay,
                        show_toolbar=show_toolbar)
    if block:
        plt.show()
    return gui
