"""
Quantum Systems with Multiple Barriers - Interactive Simulation

Switch between different potentials to see how barriers affect quantum states:
  - Infinite Well: classic particle in a box
  - Finite Well: particles can tunnel outside
  - Step: reflection/transmission barrier
  - Double Well: tunneling between two minima
  - Harmonic: parabolic potential (atom-like)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, CheckButtons, RadioButtons
import matplotlib.animation as animation
from matplotlib.lines import Line2D

# Color palette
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

# ============================================================================
# Quantum System Base Class
# ============================================================================
N_GRID = 850

class QuantumSystem:
    """Numerical solver for 1D Schrodinger equation with arbitrary potential."""
    def __init__(self, x_max=2.5, n_grid=N_GRID):
        self.x_max = x_max
        self.x = np.linspace(-x_max, x_max, n_grid)
        self.dx = self.x[1] - self.x[0]
        self.psi_cache = {}
        self.E_cache = {}
    
    def potential(self, x):
        """Override in subclass. Return V(x) as array."""
        return np.zeros_like(x)
    
    def _solve_schrodinger(self, n_max=6):
        """Solve Schrodinger equation using finite differences."""
        V = self.potential(self.x)
        N = len(self.x)
        
        # Hamiltonian: H = -d2/dx2 + V  (natural units)
        diag = 2.0 / (self.dx**2) * np.ones(N) + V
        off_diag = -1.0 / (self.dx**2) * np.ones(N-1)
        
        H = np.diag(diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
        
        # Solve eigenvalue problem
        eigenvalues, eigenvectors = np.linalg.eigh(H)
        
        # Store first n_max states
        for idx in range(min(n_max, len(eigenvalues))):
            psi = eigenvectors[:, idx]
            # Normalize
            psi = psi / np.sqrt(np.sum(psi**2) * self.dx)
            # Phase convention
            if np.sum(psi[:len(psi)//2]) < 0:
                psi = -psi
            
            E = eigenvalues[idx]
            self.psi_cache[idx+1] = psi
            self.E_cache[idx+1] = max(E, 0.01)
    
    def psi(self, n):
        if n not in self.psi_cache:
            self._solve_schrodinger(n)
        return self.psi_cache.get(n, np.zeros_like(self.x))
    
    def energy(self, n):
        if n not in self.E_cache:
            self._solve_schrodinger(n)
        return self.E_cache.get(n, float(n**2))
    
    def prob(self, n):
        return self.psi(n) ** 2
    
    def superposition(self, ns, t):
        """Time-evolved equal-weight superposition."""
        c = 1.0 / np.sqrt(len(ns))
        psi_t = np.zeros(len(self.x), dtype=complex)
        for n in ns:
            E = self.energy(n)
            psi_t += c * self.psi(n) * np.exp(-1j * E * t)
        return psi_t


# ============================================================================
# Potential Models
# ============================================================================

class InfinitePotentialWell(QuantumSystem):
    """Classic particle in a box."""
    def __init__(self, width=1.0):
        super().__init__(x_max=width/2 + 0.5)
        self.width = width
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x):
        V = np.zeros_like(x)
        V[np.abs(x) > self.width/2] = 1e10
        return V


class FiniteSquareWell(QuantumSystem):
    """Finite well: particles can escape and tunnel."""
    def __init__(self, width=1.0, depth=10.0):
        super().__init__(x_max=width/2 + 1.2)
        self.width = width
        self.depth = depth
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x):
        V = np.full_like(x, self.depth)
        V[np.abs(x) <= self.width/2] = 0.0
        return V


class StepPotential(QuantumSystem):
    """Step barrier: V=0 on left, V=V0 on right."""
    def __init__(self, height=5.0):
        super().__init__(x_max=2.5)
        self.height = height
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x):
        V = np.where(x < 0, 0.0, self.height)
        return V


class DoubleWell(QuantumSystem):
    """Two potential wells separated by barrier."""
    def __init__(self, separation=1.2, width=0.5):
        super().__init__(x_max=2.8)
        self.separation = separation
        self.width = width
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x):
        # Two attractive Gaussian wells
        left = np.exp(-((x + self.separation/2)**2) / (self.width**2))
        right = np.exp(-((x - self.separation/2)**2) / (self.width**2))
        V = -6.0 * (left + right)
        return np.maximum(V, -10.0)


class HarmonicOscillator(QuantumSystem):
    """Parabolic potential: V = (w^2/2) x^2."""
    def __init__(self, omega=1.3):
        super().__init__(x_max=5.0)
        self.omega = omega
        self.psi_cache.clear(); self.E_cache.clear()
    
    def potential(self, x):
        return 0.5 * (self.omega**2) * (x**2)


# ============================================================================
# Global State
# ============================================================================
systems = {
    'Infinite Well': InfinitePotentialWell(width=1.0),
    'Finite Well': FiniteSquareWell(width=1.0, depth=10.0),
    'Step': StepPotential(height=5.0),
    'Double Well': DoubleWell(separation=1.2, width=0.5),
    'Harmonic': HarmonicOscillator(omega=1.3),
}

current_system_name = 'Infinite Well'
quantum_system = systems[current_system_name]
selected_n = [1]
anim_states = [1, 2]

# ============================================================================
# Figure Setup
# ============================================================================
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor(BG_DARK)
fig.suptitle('Quantum Mechanics with Multiple Barriers', 
             fontsize=16, color='white', fontweight='bold', y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.40,
                       left=0.06, right=0.94, top=0.92, bottom=0.22)

ax_lvl  = fig.add_subplot(gs[:, 0])   # energy levels
ax_psi  = fig.add_subplot(gs[0, 1])   # wave function
ax_prob = fig.add_subplot(gs[1, 1])   # probability
ax_anim = fig.add_subplot(gs[:, 2])   # animation

def _style(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors='white', labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(ACCENT)
    ax.set_xlabel(xlabel, color='white', fontsize=9)
    ax.set_ylabel(ylabel, color='white', fontsize=9)
    ax.set_title(title, color='white', fontsize=10)

N_MAX = 6
SCALE = 0.5

# ============================================================================
# Panel 1: Energy Levels
# ============================================================================
def draw_levels():
    ax_lvl.clear()
    _style(ax_lvl, 'Energy Levels and Potential', 'x', 'Energy')
    
    system = quantum_system
    x = system.x
    V = system.potential(x)
    
    # Draw potential
    V_norm = np.clip(V / np.max(V[V < 1e10]) if np.any(V < 1e10) else 1, -10, 10)
    ax_lvl.fill_between(x, 0, V_norm, color=POT_CLR, alpha=0.25, label='Potential')
    
    # Find reasonable energy scale
    energies = [system.energy(n) for n in range(1, N_MAX+1)]
    E_max = max(energies) * 1.2 if energies else 10
    
    legend_handles = [Line2D([0], [0], color=POT_CLR, lw=3, label='V(x)')]
    
    # Draw states
    for idx, n in enumerate(range(1, N_MAX+1)):
        E_n = system.energy(n)
        if E_n > E_max:
            continue
        
        col = LEVEL_CLRS[idx]
        psi_n = SCALE * system.psi(n)
        
        # Energy level
        lw = 2.5 if n == selected_n[0] else 1.2
        ls = '-' if n == selected_n[0] else '--'
        ax_lvl.hlines(E_n, x[0], x[-1], colors=col, linewidths=lw, 
                     linestyles=ls, alpha=0.8)
        
        # Wave function overlay
        ax_lvl.plot(x, E_n + psi_n, color=col, lw=1.8, alpha=0.9)
        ax_lvl.fill_between(x, E_n, E_n + psi_n, color=col, alpha=0.12)
        
        # Label
        ax_lvl.text(x[-1]*0.95, E_n, 'n=%d\nE=%.2f' % (n, E_n), 
                   color=col, fontsize=7, va='center', ha='right')
        legend_handles.append(Line2D([0], [0], color=col, lw=2, label='n=%d' % n))
    
    ax_lvl.set_ylim(-0.5, E_max)
    ax_lvl.set_xlim(x[0], x[-1])
    ax_lvl.legend(handles=legend_handles, fontsize=7.5, loc='upper left',
                 facecolor=BG_DARK, labelcolor='white', framealpha=0.85)

# ============================================================================
# Panel 2: Wave Function
# ============================================================================
def draw_psi():
    ax_psi.clear()
    _style(ax_psi, 'Wave Function psi_n(x)', 'Position x', 'psi_n(x)')
    
    n = selected_n[0]
    psi = quantum_system.psi(n)
    col = LEVEL_CLRS[n-1]
    
    ax_psi.plot(quantum_system.x, psi, color=col, lw=2.5, label='psi_%d' % n)
    ax_psi.fill_between(quantum_system.x, 0, psi, where=(psi >= 0),
                        color=POS_CLR, alpha=0.3, label='psi > 0')
    ax_psi.fill_between(quantum_system.x, 0, psi, where=(psi < 0),
                        color=NEG_CLR, alpha=0.3, label='psi < 0')
    ax_psi.axhline(0, color='white', lw=0.6, alpha=0.4)
    
    # Potential overlay (faint)
    V = quantum_system.potential(quantum_system.x)
    V_norm = V / np.max(np.abs(V[V < 1e10])) * 0.3 if np.any(V < 1e10) else 0
    ax_psi.fill_between(quantum_system.x, 0, V_norm, color=POT_CLR, alpha=0.15)
    
    ax_psi.legend(fontsize=8, loc='upper right',
                 facecolor=BG_DARK, labelcolor='white', framealpha=0.85)
    ax_psi.set_ylim([psi.min() * 1.2, psi.max() * 1.2])

# ============================================================================
# Panel 3: Probability Density
# ============================================================================
def draw_prob():
    ax_prob.clear()
    _style(ax_prob, 'Probability |psi_n(x)|^2', 'Position x', '|psi|^2')
    
    n = selected_n[0]
    prob = quantum_system.prob(n)
    col = LEVEL_CLRS[n-1]
    
    ax_prob.plot(quantum_system.x, prob, color=col, lw=2.5)
    ax_prob.fill_between(quantum_system.x, 0, prob, color=col, alpha=0.35)
    
    # Potential overlay
    V = quantum_system.potential(quantum_system.x)
    if np.any(V < 1e10):
        V_norm = V / np.max(np.abs(V[V < 1e10])) * np.max(prob) * 0.5
        ax_prob.fill_between(quantum_system.x, 0, V_norm, color=POT_CLR, alpha=0.15)
    
    ax_prob.legend(['|psi|^2', 'V(x)'], fontsize=8, loc='upper right',
                  facecolor=BG_DARK, labelcolor='white', framealpha=0.85)

# ============================================================================
# Panel 4: Time Evolution
# ============================================================================
_style(ax_anim, 'Time Evolution |psi(x,t)|^2', 'Position x', '|psi(x,t)|^2')
line_anim, = ax_anim.plot([], [], color=ANIM_CLR, lw=2.5)
fill_holder = [ax_anim.fill_between(quantum_system.x, 0, 
               np.zeros_like(quantum_system.x), color=ANIM_CLR, alpha=0.3)]
time_txt = ax_anim.text(0.04, 0.94, '', transform=ax_anim.transAxes,
                       color='white', fontsize=9, va='top')
states_txt = ax_anim.text(0.96, 0.94, '', transform=ax_anim.transAxes,
                         color='white', fontsize=9, va='top', ha='right')

def init_anim():
    line_anim.set_data([], [])
    return line_anim,

def step_anim(frame):
    t = frame * 0.05
    psi_t = quantum_system.superposition(anim_states, t)
    prob_t = np.abs(psi_t) ** 2
    
    line_anim.set_data(quantum_system.x, prob_t)
    time_txt.set_text('t = %.2f' % t)
    states_txt.set_text('|psi> = ' + '+'.join('|%d>' % n for n in anim_states))
    
    fill_holder[0].remove()
    fill_holder[0] = ax_anim.fill_between(quantum_system.x, 0, prob_t, 
                                         color=ANIM_CLR, alpha=0.3)
    
    ax_anim.set_ylim(0, max(prob_t)*1.2 if np.any(prob_t > 0) else 1)
    return line_anim,

ani = animation.FuncAnimation(fig, step_anim, init_func=init_anim,
                            frames=250, interval=50, repeat=True)

# ============================================================================
# Barrier Selection (Radio Buttons)
# ============================================================================
ax_radio = plt.axes([0.07, 0.12, 0.12, 0.08], facecolor=BG_DARK)
radio = RadioButtons(ax_radio, list(systems.keys()), active=0)
for lbl in radio.labels:
    lbl.set_color('white')
    lbl.set_fontsize(8)

def on_barrier_change(label):
    global current_system_name, quantum_system
    current_system_name = label
    quantum_system = systems[label]
    quantum_system.psi_cache.clear()
    quantum_system.E_cache.clear()
    selected_n[0] = 1
    fig.canvas.draw_idle()

radio.on_clicked(on_barrier_change)

# ============================================================================
# Sliders
# ============================================================================
ax_sl_n = plt.axes([0.25, 0.09, 0.25, 0.02], facecolor=BG_DARK)
ax_sl_p1 = plt.axes([0.25, 0.055, 0.25, 0.02], facecolor=BG_DARK)
ax_sl_p2 = plt.axes([0.25, 0.020, 0.25, 0.02], facecolor=BG_DARK)

sl_n = Slider(ax_sl_n, 'Quantum n', 1, N_MAX, valinit=1, valstep=1, color=ACCENT)
sl_p1 = Slider(ax_sl_p1, 'Param 1', 0.5, 3.0, valinit=1.0, color='#e94560')
sl_p2 = Slider(ax_sl_p2, 'Param 2', 0.2, 15.0, valinit=10.0, color='#e98e60')

for sl in (sl_n, sl_p1, sl_p2):
    sl.label.set_color('white')
    sl.valtext.set_color('white')

def on_n_change(val):
    selected_n[0] = int(sl_n.val)
    draw_levels(); draw_psi(); draw_prob()
    fig.canvas.draw_idle()

def on_param_change(val):
    global quantum_system
    name = current_system_name
    
    if name == 'Infinite Well':
        systems[name] = InfinitePotentialWell(width=sl_p1.val)
    elif name == 'Finite Well':
        systems[name] = FiniteSquareWell(width=sl_p1.val, depth=sl_p2.val)
    elif name == 'Step':
        systems[name] = StepPotential(height=sl_p2.val)
    elif name == 'Double Well':
        systems[name] = DoubleWell(separation=sl_p1.val, width=sl_p2.val)
    elif name == 'Harmonic':
        systems[name] = HarmonicOscillator(omega=sl_p1.val)
    
    quantum_system = systems[name]
    draw_levels(); draw_psi(); draw_prob()
    fig.canvas.draw_idle()

sl_n.on_changed(on_n_change)
sl_p1.on_changed(on_param_change)
sl_p2.on_changed(on_param_change)

# ============================================================================
# Superposition Checkboxes
# ============================================================================
ax_chk = plt.axes([0.63, 0.02, 0.12, 0.10], facecolor=BG_DARK)
chk = CheckButtons(ax_chk, ['n=1', 'n=2', 'n=3', 'n=4'], 
                   [True, True, False, False])
for txt in chk.labels:
    txt.set_color('white')
    txt.set_fontsize(8)

def on_chk(label):
    n = int(label.split('=')[1])
    if n in anim_states:
        if len(anim_states) > 1:
            anim_states.remove(n)
    else:
        anim_states.append(n)
        anim_states.sort()

chk.on_clicked(on_chk)

# ============================================================================
# Initial Draw
# ============================================================================
draw_levels()
draw_psi()
draw_prob()

plt.show()
