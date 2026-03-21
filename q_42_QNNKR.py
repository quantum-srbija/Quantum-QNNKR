"""
QNNKR - Quantum Neural Network Kernel Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from scipy.optimize import minimize as scipy_minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
LAMBDA_REG = 0.01
MAXITER = 150


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def trainable_kernel_circuit(x, theta):
    qc = QuantumCircuit(NUM_QUBITS)

    for i in range(NUM_QUBITS):
        qc.ry(x[i], i)

    idx = 0
    for i in range(NUM_QUBITS):
        qc.ry(theta[idx], i)
        idx += 1
    for i in range(NUM_QUBITS - 1):
        qc.cx(i, i + 1)
    for i in range(NUM_QUBITS):
        qc.rz(theta[idx], i)
        idx += 1

    for i in range(NUM_QUBITS):
        qc.ry(x[i] * theta[idx], i)
        idx += 1

    for i in range(NUM_QUBITS):
        qc.ry(theta[idx], i)
        idx += 1
    for i in range(NUM_QUBITS - 1):
        qc.cz(i, i + 1)
    qc.cz(NUM_QUBITS - 1, 0)

    return qc


def num_kernel_params():
    return NUM_QUBITS * 4


def compute_trainable_kernel(X_feats, theta):
    n = len(X_feats)
    svs = []
    for x in X_feats:
        qc = trainable_kernel_circuit(x, theta)
        sv = Statevector.from_instruction(qc)
        svs.append(sv)

    K = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            fid = abs(svs[i].inner(svs[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def kernel_ridge(K, y, lam=LAMBDA_REG):
    n = K.shape[0]
    alpha = np.linalg.solve(K + lam * np.eye(n), y)
    return K @ alpha


def train_kernel(X_feats, y):
    n_p = num_kernel_params()
    theta0 = np.random.uniform(0, 2 * np.pi, n_p)

    def cost(theta):
        K = compute_trainable_kernel(X_feats, theta)
        pred = kernel_ridge(K, y)
        return float(np.mean((pred - y) ** 2))

    res = scipy_minimize(cost, theta0, method='COBYLA',
                         options={'maxiter': MAXITER, 'rhobeg': 0.5})
    return res.x, res.fun


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    n_states = 1 << NUM_QUBITS
    X_feats = np.array([value_to_features(v) for v in range(n_states)])

    print(f"\n--- QNNKR ({NUM_QUBITS}q, trenirani kernel, "
          f"{num_kernel_params()} params, COBYLA {MAXITER} iter) ---")

    dists = []
    for pos in range(7):
        print(f"  Poz {pos+1}...", end=" ", flush=True)
        y = build_empirical(draws, pos)

        theta_opt, loss = train_kernel(X_feats, y)
        K_opt = compute_trainable_kernel(X_feats, theta_opt)
        pred = kernel_ridge(K_opt, y)

        pred = pred - pred.min()
        if pred.sum() > 0:
            pred /= pred.sum()
        dists.append(pred)

        top_idx = np.argsort(pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{pred[i]:.3f}" for i in top_idx)
        print(f"loss={loss:.6f}  rang={np.linalg.matrix_rank(K_opt)}  "
              f"{info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QNNKR, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()


"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- QNNKR (5q, trenirani kernel, 20 params, COBYLA 150 iter) ---
  Poz 1... loss=0.000000  rang=32  1:0.169 | 2:0.147 | 3:0.131
  Poz 2... loss=0.000000  rang=32  8:0.086 | 5:0.076 | 9:0.076
  Poz 3... loss=0.000000  rang=32  13:0.064 | 12:0.063 | 14:0.062
  Poz 4... loss=0.000000  rang=32  23:0.064 | 21:0.063 | 18:0.063
  Poz 5... loss=0.000000  rang=32  29:0.065 | 26:0.064 | 27:0.063
  Poz 6... loss=0.000000  rang=32  33:0.084 | 32:0.081 | 35:0.080
  Poz 7... loss=0.000000  rang=32  7:0.182 | 38:0.153 | 37:0.133

==================================================
Predikcija (QNNKR, deterministicki, seed=39):
[1, 8, 13, 23, 29, 33, 38]
==================================================
"""



"""
QNNKR - Quantum Neural Network Kernel Regression

Trenirani kvantni kernel: umesto fiksnog ZZFeatureMap, kolo ima 20 trenirajucih parametara koji se optimizuju
Struktura: Ry enkodiranje → trenirajuci Ry+CX+Rz → data-dependent sloj (x*theta interakcija) → trenirajuci Ry+CZ ring
Kernel se prilagodjava podacima za svaku poziciju - razlicite pozicije dobijaju razlicite optimalne kernele
COBYLA 150 iter optimizuje kernel parametre tako da ridge regresija daje minimalan MSE
Za razliku od svih prethodnih kernel modela (fiksni ZZFeatureMap), ovde je sam kernel naucen
Deterministicki, Statevector
"""
