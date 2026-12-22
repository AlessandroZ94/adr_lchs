# LCHS for the advection–diffusion–reaction equation

Classical simulation of a quantum algorithm for the 1D advection–diffusion–reaction (ADR) equation. Space is discretized with a QFT-based pseudo-spectral method, and the non-unitary time evolution is implemented by a Linear Combination of Hamiltonian Simulation (LCHS), built as a Qiskit circuit and run as a statevector. The repository also contains scripts for the success probability, query counts and gate-cost estimates.

## Problem

On a periodic domain $[0, L)$ with $N = 2^n$ grid points ($n$ = number of system qubits):

$$
\partial_t \phi + \partial_x\big(c(x) \phi\big) = \mu \partial_{xx}\phi - a(x)\phi
$$

After discretization, $\phi(t) = e^{-At}\phi(0)$ with

$$
A = -\mu\mathcal{D}_2 + \tfrac12 (C\mathcal{D}_1 + \mathcal{D}_1 C) + \tfrac12 C' + R,
$$

where $\mathcal{D}_1, \mathcal{D}_2$ are the spectral derivative matrices (diagonal in Fourier space) and $C$, $C'$, $R$ are diagonal matrices holding $c$, $\partial_x c$ and $a$.

LCHS splits $A = \mathcal{L} + iH$ into Hermitian parts and approximates $e^{-At}$ by a weighted sum of unitaries $e^{-i(\omega_j \mathcal{L} + H)t}$. The sum is applied with a PREPARE–SELECT–PREPARE† circuit on an ancilla register, postselected on the all-zero ancilla state. If $a + \tfrac12\partial_x c$ is negative anywhere, $\mathcal{L}$ is shifted to stay positive semidefinite, and the shift is undone classically.

## Setup

The pinned dependencies need Python 3.11 or later. The plots use `text.usetex`, so a LaTeX installation is also required; to do without one, set `"text.usetex": False` in the script you are running.

```bash
git clone https://github.com/AlessandroZ94/adr_qft.git
cd adr_qft
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Run the scripts from the repository root, since they write to `./figures/`. Each one opens its plots in a window; prefix the command with `MPLBACKEND=Agg` to only save the PDFs.

```bash
python lchs_adr_simulation.py
```

| Script | What it computes | Output in `figures/` |
| --- | --- | --- |
| `lchs_adr_simulation.py` | LCHS circuit vs. matrix exponential of the same discretization, at several times | `diff_adv_*.pdf`, `diff_adv_error_*.pdf` |
| `exact_vs_spectral.py` | Convergence in $N$ of the spectral discretization to the analytical solution (constant coefficients, point source) | `exact_*.pdf`, `exact_error_*.pdf` |
| `probability.py` | Success-probability estimate $e^{-2}\lVert U(t)\rVert^2$ over time, with the characteristic time scales | `prob_decay_*.pdf` |
| `queries.py` | Oracle queries vs. time for several precisions $\epsilon$ | `queries.pdf` |
| `cost.py` | Total gate cost vs. number of qubits for several times | `totalcost.pdf` |
| `cost_d.py` | Total gate cost vs. number of qubits for spatial dimension $d = 1, 2, 3$ | `totalcost_d.pdf` |

There are no command-line options: parameters are set as variables in each script. The existing figures cover more than one setting, for example `mu = 0.1` and `mu = 0.001` in `lchs_adr_simulation.py`, `t = 0.5` and `t = 10` in `exact_vs_spectral.py`, and `a_am = 0.0` and `0.1` in `probability.py`.

**Memory:** the SELECT operator is stored as a dense matrix of size $2JN \times 2JN$, where $2J$ is the number of LCHS terms. With the default `n_qubits = 5` ($J = 128$), `lchs_adr_simulation.py` peaked at about 12 GB and took about 47 s on a laptop with 24 GB of RAM. Each extra qubit at least quadruples the matrix, so start with `n_qubits = 3` or `4` on smaller machines. The other scripts finish in a second or two.

## Using the solver directly

`lchs.py` holds the LCHS solver and the classical reference solvers:

```python
import numpy as np
from lchs import lchs, spectral_diff_adv

n, t, mu, L = 3, 1.0, 0.1, 2 * np.pi
x = np.linspace(0, L, 2**n, endpoint=False)
c = 0.2 - 0.1 * np.cos(x)      # velocity
cx = 0.1 * np.sin(x)           # its derivative
a = 0.2 + 0.1 * np.sin(x)      # reaction coefficient

phi0 = np.exp(-0.5 * ((x - L / 2) / (L / 10))**2)
phi0 /= np.linalg.norm(phi0)   # must have unit norm

phi, p = lchs(n, t, cx, c, mu, L, a=a, init_state=phi0, eps=1e-3, normalize=False)
ref = spectral_diff_adv(n, t, cx, c, mu, L, a, phi0, normalize=False)
print(p, np.linalg.norm(phi - ref))  # success probability ≈ 0.116, error ≈ 2e-7
```

- `eps` is the target precision and sets the number of LCHS terms. Use `fixed_J=True, J=...` (a power of two) to choose it yourself.
- `normalize=True` (the default) returns a unit-norm state; `False` keeps the physical decay of the norm.

| Reference solver | Space | Time |
| --- | --- | --- |
| `spectral_diff_adv` | spectral | matrix exponential |
| `fe_spectral_diff_adv` | spectral | forward Euler |
| `fe_fd_diff_adv` | central finite differences | forward Euler |
| `be_fd_diff_adv` | central finite differences | backward Euler |
