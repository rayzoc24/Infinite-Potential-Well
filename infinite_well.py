"""
Infinite Potential Well + Multiple Barriers — Interactive Quantum Simulation
=============================================================================
Controls:
  - Barrier Type buttons    : switch between different potentials
  - Quantum Number n slider : select energy eigenstate (1–6)
  - Well/Barrier params     : adjust width, depth, frequency
  - Superposition checkboxes: pick states for time-evolution panel
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, CheckButtons, RadioButtons
import matplotlib.animation as animation
from matplotlib.lines import Line2D
from scipy.integrate import odeint
from scipy.optimize import brentq

# ── colour palette ────────────────────────────────────────────────────────────
BG_DARK   = '#1a1a2e'
BG_PANEL  = '#0f3460'
ACCENT    = '#4a90d9'
WALL_CLR  = '#00d4ff'
POS_CLR   = '#80ffdb'
NEG_CLR   = '#ff6b6b'
CLASS_CLR = '#ffd700'
ANIM_CLR  = '#00ff88'
LEVEL_CLRS = plt.cm.plasma(np.linspace(0.1, 0.9, 6))
POT_CLR   = '#ff9500'

# ── physics base class ───────────────────────────────────────────────────────
N_GRID = 800   # spatial grid points

class QuantumSystem:
    """Base quantum system with potential."""
    def __init__(self, x_max: float = 2.0, n_grid: int = N_GRID):
        self.x_max = x_max
        self.x = np.linspace(-x_max, x_max, n_grid)
        self.dx = self.x[1] - self.x[0]
        self.psi_cache = {}
        self.E_cache = {}
    
    def potential(self, x: np.ndarray) -> np.ndarray:
        """Override in subclass."""
        return np.zeros_like(x)
    
    def get_psi_E(self, n: int):
        """Get wave function and energy for state n (cached)."""
        if n not in self.psi_cache:
            self._solve_schrodinger(n)
        return self.psi_cache[n], self.E_cache[n]
    
    def psi(self, n: int) -> np.ndarray:
        psi, _ = self.get_psi_E(n)
        return psi
    
    def energy(self, n: int) -> float:
        _, E = self.get_psi_E(n)
        return E
    
    def prob(self, n: int) -> np.ndarray:
        return self.psi(n) ** 2
    
    def superposition(self, ns: list, t: float) -> np.ndarray:
        c = 1.0 / np.sqrt(len(ns))
        psi_t = np.zeros(len(self.x), dtype=complex)
        for n in ns:
            E_n = self.energy(n)
            psi_t += c * self.psi(n) * np.exp(-1j * E_n * t)
        return psi_t
    
    def _solve_schrodinger(self, n: int):
        """Numerical solution using finite difference + eigenvalue search."""
        V = self.potential(self.x)
        
        # Construct kinetic operator: -d²/dx² (in normalized units ℏ²=1, m=1)
        # Using finite differences: -1/dx² * [1, -2, 1]
        N = len(self.x)
        diag = 2.0 / (self.dx**2) * np.ones(N) + V
        off_diag = -1.0 / (self.dx**2) * np.ones(N-1)
        
        A = np.diag(diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
        eigenvalues, eigenvectors = np.linalg.eigh(A)
        
        # Get n-th state (0-indexed), normalize
        psi = eigenvectors[:, n-1]
        psi = psi / np.sqrt(np.sum(psi**2) * self.dx)
        E = eigenvalues[n-1]
        
        self.psi_cache[n] = psi
        self.E_cache[n] = max(E, 0.1)  # avoid negative energies display


class InfinitePotentialWell(QuantumSystem):
    """Particle in a box: V=0 inside, V=∞ outside."""
    def __init__(self, width: float = 1.0):
        super().__init__(x_max=width/2 + 0.3)
        self.width = width
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x: np.ndarray) -> np.ndarray:
        V = np.zeros_like(x)
        outside = (np.abs(x) > self.width / 2)
        V[outside] = 1e6  # "infinite"
        return V


class FiniteSquareWell(QuantumSystem):
    """Finite square well: particles can tunnel outside."""
    def __init__(self, width: float = 1.0, depth: float = 10.0):
        super().__init__(x_max=width/2 + 1.0)
        self.width = width
        self.depth = depth
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x: np.ndarray) -> np.ndarray:
        V = np.full_like(x, self.depth)
        inside = (np.abs(x) <= self.width / 2)
        V[inside] = 0.0
        return V


class StepPotential(QuantumSystem):
    """Step potential: V=0 for x<0, V=V0 for x>0."""
    def __init__(self, step_height: float = 5.0):
        super().__init__(x_max=2.0)
        self.step_height = step_height
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x: np.ndarray) -> np.ndarray:
        V = np.where(x < 0, 0.0, self.step_height)
        return V


class DoubleWell(QuantumSystem):
    """Double potential well (potential as -1/(1+x²/a²))²."""
    def __init__(self, separation: float = 1.5, width: float = 0.4):
        super().__init__(x_max=2.5)
        self.separation = separation
        self.width = width
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x: np.ndarray) -> np.ndarray:
        # Two Gaussian wells
        well_left = np.exp(-((x + self.separation/2)**2) / self.width**2)
        well_right = np.exp(-((x - self.separation/2)**2) / self.width**2)
        V = -5.0 * (well_left + well_right)
        V = np.maximum(V, -8.0)  # cap at -8
        return V


class HarmonicOscillator(QuantumSystem):
    """Harmonic potential: V = (1/2) ω² x²."""
    def __init__(self, omega: float = 1.5):
        super().__init__(x_max=4.0)
        self.omega = omega
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * (self.omega ** 2) * (x ** 2)


# ── shared state ──────────────────────────────────────────────────────────────
quantum_system = InfinitePotentialWell(width=1.0)
selected_n     = [1]
anim_states    = [1, 2]
barrier_type   = 'Infinite Well'  # current barrier


# ══════════════════════════════════════════════════════════════════════════════
# Figure layout
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(15, 9))
fig.patch.set_facecolor(BG_DARK)
fig.suptitle(
    'Infinite Potential Well  —  Interactive Quantum Simulation',
    fontsize=15, color='white', fontweight='bold', y=0.98
)

gs = gridspec.GridSpec(
    2, 3, figure=fig,
    hspace=0.42, wspace=0.38,
    left=0.07, right=0.93, top=0.92, bottom=0.20
)

ax_lvl  = fig.add_subplot(gs[:, 0])   # energy-level + ψ overview
ax_psi  = fig.add_subplot(gs[0, 1])   # single wave function
ax_prob = fig.add_subplot(gs[1, 1])   # probability density
ax_anim = fig.add_subplot(gs[:, 2])   # time-evolution


def _style(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors='white', labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(ACCENT)
    ax.set_xlabel(xlabel, color='white', fontsize=9)
    ax.set_ylabel(ylabel, color='white', fontsize=9)
    ax.set_title(title, color='white', fontsize=10)


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 — energy levels + wave functions overview
# ══════════════════════════════════════════════════════════════════════════════
N_MAX = 6
SCALE = 0.75   # visual amplitude for ψ in the levels diagram

def draw_levels():
    ax_lvl.clear()
    _style(ax_lvl, 'Energy Levels & Wave Functions', 'Position  x / L', 'Energy  (units of E₁)')
    L = well.L

    # potential walls
    wall_h = N_MAX ** 2 + 4
    ax_lvl.fill_betweenx([0, wall_h], -0.28, 0,   color=WALL_CLR, alpha=0.25)
    ax_lvl.fill_betweenx([0, wall_h],     L, L + 0.28, color=WALL_CLR, alpha=0.25)
    ax_lvl.axvline(0,   color=WALL_CLR, lw=3)
    ax_lvl.axvline(L,   color=WALL_CLR, lw=3)

    legend_handles = [
        Line2D([0], [0], color=WALL_CLR, lw=3, label='Potential wall  V → ∞')
    ]

    for idx, n in enumerate(range(1, N_MAX + 1)):
        E_n = well.energy(n)
        col = LEVEL_CLRS[idx]

        # dashed energy level
        lw = 2.5 if n == selected_n[0] else 1.2
        ls = '-' if n == selected_n[0] else '--'
        ax_lvl.hlines(E_n, 0, L, colors=col, linewidths=lw, linestyles=ls, alpha=0.85)

        # wave function overlaid
        psi_n = SCALE * well.psi(n)
        ax_lvl.plot(well.x, E_n + psi_n, color=col, lw=1.8, alpha=0.95)
        ax_lvl.fill_between(well.x, E_n, E_n + psi_n, color=col, alpha=0.18)

        # label
        ax_lvl.text(L + 0.06, E_n,
                    f'n={n}  E={E_n:.0f}E₁',
                    color=col, fontsize=7.5, va='center')

        legend_handles.append(Line2D([0], [0], color=col, lw=2, label=f'n = {n}'))

    ax_lvl.set_xlim(-0.28, L + 0.65)
    ax_lvl.set_ylim(-1, N_MAX ** 2 + 5)
    ax_lvl.legend(handles=legend_handles, fontsize=7, loc='upper left',
                  facecolor=BG_DARK, labelcolor='white', framealpha=0.85)


# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 — wave function ψ_n(x)
# ══════════════════════════════════════════════════════════════════════════════
def draw_psi():
    ax_psi.clear()
    _style(ax_psi, f'Wave Function  ψₙ(x)', 'Position  x / L', 'ψₙ(x)')
    n   = selected_n[0]
    psi = well.psi(n)
    col = LEVEL_CLRS[n - 1]

    ax_psi.plot(well.x, psi, color=col, lw=2.5, label=f'ψ_{n}(x)')
    ax_psi.fill_between(well.x, 0, psi, where=(psi >= 0),
                        color=POS_CLR, alpha=0.35, label='ψ > 0')
    ax_psi.fill_between(well.x, 0, psi, where=(psi <  0),
                        color=NEG_CLR, alpha=0.35, label='ψ < 0')
    ax_psi.axhline(0, color='white', lw=0.6, alpha=0.4)
    ax_psi.axvline(well.L / 2, color=CLASS_CLR, lw=1, ls=':', alpha=0.7)

    # nodes
    for k in range(1, n):
        node_x = well.L * k / n
        ax_psi.axvline(node_x, color='grey', lw=0.8, ls='--', alpha=0.55)

    ax_psi.set_title(f'Wave Function  ψₙ(x)   [n = {n}]', color='white', fontsize=10)
    dx = well.delta_x(n)
    ax_psi.text(0.04, 0.93,
                f'⟨x⟩ = L/2\nΔx = {dx:.3f} L\nNodes = {n-1}',
                transform=ax_psi.transAxes, color='white', fontsize=8.5,
                va='top', bbox=dict(facecolor=BG_DARK, alpha=0.75, boxstyle='round,pad=0.3'))
    ax_psi.legend(fontsize=8, loc='lower right',
                  facecolor=BG_DARK, labelcolor='white', framealpha=0.85)


# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 — probability density |ψ_n(x)|²
# ══════════════════════════════════════════════════════════════════════════════
def draw_prob():
    ax_prob.clear()
    _style(ax_prob, f'Probability Density  |ψₙ(x)|²', 'Position  x / L', '|ψₙ(x)|²')
    n    = selected_n[0]
    p    = well.prob(n)
    col  = LEVEL_CLRS[n - 1]

    ax_prob.plot(well.x, p, color=col, lw=2.5)
    ax_prob.fill_between(well.x, 0, p, color=col, alpha=0.4)

    # classical (uniform) probability
    ax_prob.axhline(1.0 / well.L, color=CLASS_CLR, lw=1.5, ls='--',
                    label='Classical  1/L')
    ax_prob.axvline(well.L / 2,   color='white', lw=1.2, ls=':',
                    alpha=0.7, label='⟨x⟩ = L/2')

    ax_prob.set_title(f'Probability Density  |ψₙ(x)|²   [n = {n}]', color='white', fontsize=10)
    ax_prob.legend(fontsize=8, loc='upper right',
                   facecolor=BG_DARK, labelcolor='white', framealpha=0.85)


# ══════════════════════════════════════════════════════════════════════════════
# Panel 4 — time-evolution of a superposition
# ══════════════════════════════════════════════════════════════════════════════
_style(ax_anim, 'Time Evolution  |⟨x|ψ(t)⟩|²', 'Position  x / L', '|ψ(x, t)|²')
ax_anim.axhline(1.0 / well.L, color=CLASS_CLR, lw=1, ls='--', alpha=0.6, label='Classical')
ax_anim.set_xlim(0, well.L)
ax_anim.set_ylim(0, 5.5)

line_anim, = ax_anim.plot([], [], color=ANIM_CLR, lw=2.5)
fill_holder = [ax_anim.fill_between(well.x, 0, np.zeros(N_GRID), color=ANIM_CLR, alpha=0.35)]
time_txt    = ax_anim.text(0.04, 0.94, '', transform=ax_anim.transAxes,
                           color='white', fontsize=9, va='top')
states_txt  = ax_anim.text(0.96, 0.94, '', transform=ax_anim.transAxes,
                           color='white', fontsize=9, va='top', ha='right')
ax_anim.legend(fontsize=8, loc='upper center',
               facecolor=BG_DARK, labelcolor='white', framealpha=0.85)

def _refresh_anim_axes():
    ax_anim.set_xlim(0, well.L)

def init_anim():
    line_anim.set_data([], [])
    time_txt.set_text('')
    return line_anim,

def step_anim(frame):
    t       = frame * 0.06
    psi_t   = well.superposition(anim_states, t)
    prob_t  = np.abs(psi_t) ** 2

    line_anim.set_data(well.x, prob_t)
    time_txt.set_text(f't = {t:.2f}  ℏ/E₁')
    states_txt.set_text('|ψ⟩ = ' + '+'.join(f'|{n}⟩' for n in anim_states)
                        + f'  /√{len(anim_states)}')

    fill_holder[0].remove()
    fill_holder[0] = ax_anim.fill_between(well.x, 0, prob_t, color=ANIM_CLR, alpha=0.35)
    return line_anim,

ani = animation.FuncAnimation(
    fig, step_anim, init_func=init_anim,
    frames=300, interval=50, blit=False, repeat=True
)


# ══════════════════════════════════════════════════════════════════════════════
# Sliders
# ══════════════════════════════════════════════════════════════════════════════
ax_sl_n = plt.axes([0.08, 0.09, 0.30, 0.025], facecolor=BG_DARK)
ax_sl_L = plt.axes([0.08, 0.05, 0.30, 0.025], facecolor=BG_DARK)

sl_n = Slider(ax_sl_n, 'Quantum number  n', 1, N_MAX, valinit=1, valstep=1, color=ACCENT)
sl_L = Slider(ax_sl_L, 'Well width  L',     0.5, 3.0, valinit=1.0,          color='#e94560')

for sl in (sl_n, sl_L):
    sl.label.set_color('white')
    sl.valtext.set_color('white')

def on_n_change(val):
    selected_n[0] = int(sl_n.val)
    draw_levels(); draw_psi(); draw_prob()
    fig.canvas.draw_idle()

def on_L_change(val):
    well.L = sl_L.val
    well.x = np.linspace(0.0, well.L, N_GRID)
    ax_anim.set_xlim(0, well.L)
    draw_levels(); draw_psi(); draw_prob()
    fig.canvas.draw_idle()

sl_n.on_changed(on_n_change)
sl_L.on_changed(on_L_change)


# ══════════════════════════════════════════════════════════════════════════════
# CheckButtons — choose superposition states for time-evolution panel
# ══════════════════════════════════════════════════════════════════════════════
ax_chk = plt.axes([0.50, 0.02, 0.15, 0.11], facecolor=BG_DARK)
ax_chk.set_title('Superposition\nstates', color='white', fontsize=8)

chk_labels  = ['n=1', 'n=2', 'n=3', 'n=4']
chk_default = [True, True, False, False]
chk = CheckButtons(ax_chk, chk_labels, chk_default)
for txt in chk.labels:
    txt.set_color('white')
    txt.set_fontsize(8)

def on_chk(label):
    n = int(label.split('=')[1])
    if n in anim_states:
        if len(anim_states) > 1:            # need at least one state
            anim_states.remove(n)
    else:
        anim_states.append(n)
        anim_states.sort()

chk.on_clicked(on_chk)


# ══════════════════════════════════════════════════════════════════════════════
# Formula banner
# ══════════════════════════════════════════════════════════════════════════════
formula = (
    r'$V(x)=0\ (0<x<L)\ ,\ \infty\ \mathrm{otherwise}$'
    r'        $\psi_n(x)=\sqrt{\dfrac{2}{L}}\sin\!\left(\dfrac{n\pi x}{L}\right)$'
    r'        $E_n = n^2\,\dfrac{\pi^2\hbar^2}{2mL^2} = n^2 E_1$'
)
fig.text(0.50, 0.005, formula, ha='center', color='#c0c0c0', fontsize=9,
         bbox=dict(facecolor=BG_DARK, alpha=0.85, boxstyle='round,pad=0.35'))


# ══════════════════════════════════════════════════════════════════════════════
# Initial draw & show
# ══════════════════════════════════════════════════════════════════════════════
draw_levels()
draw_psi()
draw_prob()

plt.show()
