import numpy as np
import gymnasium as gym
from gymnasium import spaces
from ldpc import bposd_decoder


class MIMEnv(gym.Env):
    """
    RL-driven MIM environment.

    Action: Discrete(n_A_bins * n_e_bins)
      - decoded to (a_bin, e_bin) = divmod(action, n_e_bins)
      - a_bin -> A in [d0 - 0.5, Amin - 1.0]
      - e_bin -> e in {1, ..., error_max}

    Observation (9D):
      [k/n, H_density, min_row_wt/n, delta/n, dt/n, A_norm, e/n,
       stagnation/nb_test, Amin_norm]

    Reward (training only uses d_true):
      - small step cost
      - reward for reducing dt (with speed bonus)
      - milestone bonuses as gap to d_true shrinks
      - PBRS on |dt - d_true|
      - +1000 terminal bonus when dt == d_true
    """

    def __init__(
        self,
        df_split,
        is_training=True,
        nb_test=2000,
        eval_max_steps=None,
        error_max=8,
        n_A_bins=64,
        n_e_bins=4,
        n_decodes_per_step=4,
        osd_order=4,
    ):
        super().__init__()
        self.dataset = df_split
        self.is_training = is_training

        self.nb_test = nb_test
        self.eval_max_steps = eval_max_steps if eval_max_steps is not None else nb_test
        self.error_max = error_max
        self.n_A_bins = n_A_bins
        self.n_e_bins = n_e_bins
        self.n_decodes_per_step = n_decodes_per_step
        self.osd_order = osd_order

        self.action_space = spaces.Discrete(self.n_A_bins * self.n_e_bins)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(9,), dtype=np.float32
        )

        self.nb_iter = 0
        self.stagnation = 0
        self.dt_history = []

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        specific_code = options.get("specific_code", None)

        if specific_code is not None:
            self.current_code = specific_code
        else:
            self.current_code = self.dataset.sample(1).iloc[0]

        self.n = int(self.current_code["n"])
        self.k = int(self.current_code["k"])
        self.d_true = int(self.current_code["d_true"])
        self.G = self.current_code["G_matrix"]
        self.H = self.current_code["H_matrix"]

        self.d0 = 1
        self.d1 = int(np.sum(self.G, axis=1).min())
        self.dt = self.d1
        self.Amin = self.d1 + 0.5
        self.dt_history = [self.dt]

        self.A = self.d0 - 0.5
        self.e = 1

        self.nb_iter = 0
        self.stagnation = 0

        self.bpd = bposd_decoder(
            self.H,
            error_rate=0.1,
            max_iter=self.n,
            bp_method="ms",
            osd_method="osd_cs",
            osd_order=self.osd_order,
        )

        return self._get_obs(), {}

    # ------------------------------------------------------------------
    def step(self, action):
        self.nb_iter += 1
        terminated = False
        truncated = False

        # ---------- 1. Decode action -> (A, e) ----------
        a_bin, e_bin = divmod(int(action), self.n_e_bins)

        A_lo = self.d0 - 0.5
        A_hi = max(self.Amin - 1.0, A_lo + 1.0)
        if self.n_A_bins > 1:
            self.A = A_lo + (a_bin / (self.n_A_bins - 1)) * (A_hi - A_lo)
        else:
            self.A = A_lo
        self.e = int(np.clip(e_bin + 1, 1, self.error_max))

        # ---------- 2. Run n_decodes_per_step decodes, keep best wt ----------
        best_wt = self.n
        for _ in range(self.n_decodes_per_step):
            Y = np.full(self.n, -1.0)
            indices = np.random.choice(self.n, self.e, replace=False)
            random_weights = np.random.rand(self.e)
            chunks = (random_weights / np.sum(random_weights)) * self.A
            Y[indices] += chunks

            p = 1.0 / (1.0 + np.exp(2.0 * Y))
            r = (Y > 0).astype(int)
            syndrome = (self.H @ r) % 2
            self.bpd.update_channel_probs(p)
            error = self.bpd.decode(syndrome)
            word = (r + error) % 2
            wt = int(np.sum(word))
            if 0 < wt < best_wt:
                best_wt = wt

        # ---------- 3. Reward ----------
        old_dt = self.dt
        time_fraction = self.nb_iter / self.nb_test
        remaining_fraction = 1.0 - time_fraction

        reward = -0.02 - time_fraction * 0.2

        if 0 < best_wt < self.dt:
            weight_drop_reward = (self.dt - best_wt) * 50.0
            speed_bonus = remaining_fraction * 50.0
            reward += weight_drop_reward + speed_bonus

            self.dt = best_wt
            self.Amin = self.A
            self.stagnation = 0

            # gap = self.dt - self.d_true
            # if gap == 2:
            #     reward += 50.0
            # if gap == 1:
            #     reward += 150.0
        else:
            self.stagnation += 1
            reward -= self.stagnation / self.nb_test

        # PBRS — training only
        if self.is_training:
            phi_old = -abs(old_dt - self.d_true)*2.0
            phi_new = -abs(self.dt - self.d_true)*2.0
            reward += 0.999 * phi_new - phi_old

        self.dt_history.append(self.dt)

        # ---------- 4. Termination ----------
        if self.dt == self.d_true:
            if self.is_training:
                reward += 1000.0
            terminated = True

        # ---------- 5. Truncation ----------
        if self.nb_iter >= (self.nb_test if self.is_training else self.eval_max_steps):
            truncated = True

        info = {}
        if terminated or truncated:
            info["dt_history"] = self.dt_history
            info["dt_final"] = self.dt
            info["d_true"] = self.d_true
            info["nb_iter"] = self.nb_iter

        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def _get_obs(self):
        A_lo = self.d0 - 0.5
        A_hi = self.d1 + 1.0
        denom = max(1e-5, A_hi - A_lo)

        a_norm = np.clip((self.A - A_lo) / denom, 0.0, 1.0)
        amin_norm = np.clip((self.Amin - A_lo) / denom, 0.0, 1.0)

        return np.array(
            [
                float(self.current_code["code_rate"]),
                float(self.current_code["H_density"]),
                float(self.current_code["norm_min_row_wt"]),
                float(self.current_code["norm_delta"]),
                self.dt / self.n,
                a_norm,
                self.e / self.n,
                np.clip(self.stagnation / self.nb_test, 0.0, 1.0),
                amin_norm,
            ],
            dtype=np.float32,
        )