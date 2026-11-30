# RL-Accelerated Minimum Distance Computation for QC-LDPC Codes (RL-MIM)

Reinforcement learning formulation of the **Multiple Impulse Method (MIM)** for finding tight upper bounds on the minimum Hamming distance $d(C)$ of Quasi-Cyclic Low-Density Parity-Check (QC-LDPC) codes using a Deep Q-Network (DQN) and a BP+OSD soft-decision decoder (`ldpc`).

## Overview

Computing the exact minimum distance of an arbitrary linear code is NP-hard, and exact search becomes intractable as code dimensions grow. Classical MIM perturbs channel LLRs with impulse noise across a fixed $(A, e)$ sweep, which re-explores unproductive cells on every code and wastes decoder calls on all-zero or non-improving outputs.

This project frames $(A, e)$ selection as a Markov Decision Process (MDP) trained across QC-LDPC codes so a learned DQN policy jumps directly to productive perturbation regions.

### Key Formulation

- **State Space ($\mathbb{R}^9$, normalized to $[0, 1]$):** 4 static code features ($k/n$, parity-check density $H_{\text{density}}$, $d_1/n$, $1/n$) and 5 dynamic search features ($d_t/n$, normalized amplitude $A_{\text{norm}}$, normalized error count $e/n$, normalized stagnation counter, and normalized window ceiling $A_{\min,\text{norm}}$).
- **Action Space (`Discrete(256)`):** Factored into $64$ adaptive amplitude bins over $[0.5, A_{\text{hi}}]$ and $4$ error-count bins mapping to $e \in \{1, 2, 3, 4\}$, executing $4$ MIM decoder trials per step.
- **Reward & Training:** Trained with DQN (`MLP [256, 256]`, $\gamma = 0.999$, replay buffer size $200,000$, $10^6$ timesteps across $4$ parallel environments) using step cost, weight-drop + speed reward, stagnation penalty, potential-based reward shaping (PBRS), and a $+1000$ terminal bonus on reaching $d_{\text{true}}$.

## Benchmark Highlights (13 Held-Out QC-LDPC Codes)

Evaluated on 13 held-out QC-LDPC test codes under a 40,000-decoder-call budget (trained on 51 codes filtered from a 450-code parameter grid):

- **Success Rate:** RL solves **11/13** codes; classical MIM solves **12/13**.
- **Decoder Call Speedup (11 jointly-solved codes):** RL averages **6.2** decoder calls vs. **112.0** for classical MIM—a **16.0x median speedup** (range: **2.00x** to **152.0x**, peaking on `qc_P12_J4_L5_s21` with 4 calls vs. 608).
- **Failure Cases:** Both methods hit the 40,000-call cap on `qc_P6_J3_L4_s5`; classical MIM solves `qc_P6_J3_L6_s21` in 4,472 calls while RL hits the cap, reflecting training-set skew toward larger $P$ and restricting RL actions to $e \le 4$.

## Repository Structure

```text
├── src/
│   ├── mim_env.py          # Gymnasium MDP environment for RL-MIM
│   ├── regular_mim.py      # Classical MIM baseline sweep
│   ├── custom_osd.py       # BP+OSD decoder configuration/helpers
│   └── load_dataset.py     # QC-LDPC dataset loading utilities
├── helper/
│   ├── build_qc_ldpc.ipynb # QC-LDPC generation, GF(2) null space, and filtering
│   ├── regular_MIM.ipynb   # Baseline MIM experiments
│   └── ldpc_osd test.ipynb # Decoder sanity checks
├── notebooks/
│   ├── benchmark.ipynb     # Head-to-head RL vs. classical MIM evaluation
│   ├── playground.ipynb    # Interactive exploration and convergence plots
│   └── figures/            # Saved convergence figures
├── data/                   # QC-LDPC datasets (.pkl) and summary CSV
├── models/                 # Saved DQN policy checkpoint (.zip)
├── logs/                   # Training monitor logs (.csv)
└── docs/
    └── ugp2_report.pdf     # A report on the whole project, including the idea and working behind it

```

## Setup & Usage

1. Create a Python 3.11 environment and install dependencies (`numpy`, `scipy`, `gymnasium`, `stable-baselines3`, `ldpc`, `matplotlib`, `pandas`, `jupyter`).
2. Inspect and run `notebooks/benchmark.ipynb` to evaluate `models/dqn_rl_mim_qc_policy.zip` against `src/regular_mim.py` on the test split in `data/`.
3. Use `helper/build_qc_ldpc.ipynb` to generate or filter new QC-LDPC instances.
