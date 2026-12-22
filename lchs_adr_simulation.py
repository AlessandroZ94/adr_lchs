import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from lchs import lchs

def spectral_diff_adv(n, t, cx, c, mu, L, a, init_state):
    """Computes the exact pseudo-spectral solution phi(t) = exp(-At) * phi(0)."""
    N = 2**n
    j_indices = np.arange(N)
    k_indices = np.where(j_indices < N/2, j_indices, j_indices - N)
    k_vals = (2 * np.pi / L) * k_indices
    
    P = np.diag(1j * k_vals)
    P2 = np.diag(-k_vals**2)
    
    # QFT matrix
    omega = np.exp(2j * np.pi / N)
    j_mesh, k_mesh = np.meshgrid(np.arange(N), np.arange(N))
    QFT = np.power(omega, j_mesh * k_mesh) / np.sqrt(N)
    QFT_dag = QFT.conj().T
    
    D_mat = QFT @ P @ QFT_dag
    D2_mat = QFT @ P2 @ QFT_dag
    
    C_mat = np.diag(c)
    C_prime = np.diag(cx)
    R_mat = np.diag(a)
    
    # A = -mu * D^2 + 1/2 (C*D + D*C) + R + C'/2
    A_mat = -mu * D2_mat + 0.5 * (C_mat @ D_mat + D_mat @ C_mat) + R_mat + 0.5 * C_prime
    
    return expm(-A_mat * t) @ init_state

# ==== SIMULATION EXECUTION ====
n_qubits = 5

mu = 0.001
#mu = 0.1
a_am = 0.1
a_mid = 0.2
c_am = 0.1
c_mid = 0.2

N = 2**n_qubits
L = 2 * np.pi
x = np.linspace(0, L, N, endpoint=False)
x_periodic = np.concatenate((x, [L]))

# Smooth periodic velocity c(x) = -0.1*cos(x) + 0.2 (for L = 2*pi) and its derivative
k0 = 2 * np.pi / L
c = -c_am * np.cos(k0 * x) + c_mid
cx = c_am * k0 * np.sin(k0 * x)

a = a_am * np.sin(k0 * x) + a_mid

# Initial State: Gaussian
sigma = L / 20
x_0 = L / 2
state = np.exp(-0.5 * ((x - x_0) / sigma)**2)
state = state / np.linalg.norm(state)

ts = [0.5, 1.0, 1.5, 2.0]

plt.rcParams.update({
    "text.usetex": True,
    "font.size": 18,
    "text.latex.preamble": r"\usepackage{amsmath}",
    "figure.figsize": (5, 4),
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
})

plt.figure()
plt.plot(x_periodic, np.concatenate((state, [state[0]])), 'ko', markersize=4)
plt.plot(x_periodic, np.concatenate((state, [state[0]])), 'k-', label=r'$t=0$')
errs = []

for t in ts:
    lchs_state, success_prob = lchs(
        n_qubits,
        t,
        cx,
        c,
        mu,
        L,
        a=a,
        init_state=state,
        eps=1e-3,
        fixed_J=False,
        normalize=False,
    )
    exact = spectral_diff_adv(n_qubits, t, cx, c, mu, L, a, init_state=state)
    lchs_real = np.real(lchs_state)
    exact_real = np.real(exact)
    errs.append(np.linalg.norm(lchs_real - exact_real))

    # Normalize on the N-point grid before periodic wrap
    lchs_norm = lchs_real / np.linalg.norm(lchs_real)
    exact_norm = exact_real / np.linalg.norm(exact_real)

    line, = plt.plot(x_periodic, np.concatenate((lchs_norm, [lchs_norm[0]])), 'o', markersize=4)
    color = line.get_color()
    plt.plot(x_periodic, np.concatenate((exact_norm, [exact_norm[0]])), '-', color=color, label=f'$t={t:.1f}$')

plt.xlabel(r'$x$')
plt.ylabel(r'$|\phi\rangle$')
plt.legend(loc='best', fontsize=14)
parameter_suffix = f'D{mu:g}_a_am{a_am:g}_c_am{c_am:g}_c_mid{c_mid:g}'
plt.savefig(f'./figures/diff_adv_{parameter_suffix}.pdf', bbox_inches='tight')
plt.show()

plt.figure()
plt.semilogy(ts, errs, 'o-')
plt.xlabel(r'$t$')
plt.ylabel(r'$||\boldsymbol{\phi} - \boldsymbol{\phi}_{h}||$')
plt.savefig(f'./figures/diff_adv_error_{parameter_suffix}.pdf', bbox_inches='tight')
plt.show()