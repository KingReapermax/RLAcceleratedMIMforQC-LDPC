import numpy as np
import pandas as pd


def load_dataset(path="../data/qc_ldpc_solvable.pkl"):
    """
    Load a prepared code dataset.

    - .pkl  : produced by scrape/build_qc_ldpc.ipynb. Already has
              G_matrix, H_matrix, code_rate, H_density,
              norm_min_row_wt, norm_delta, d1.
    - .csv  : legacy BCH flat-string format (kept for reference).
    """
    if str(path).endswith(".pkl"):
        df = pd.read_pickle(path)
        if "d1" not in df.columns:
            df["d1"] = df["G_matrix"].apply(lambda G: int(G.sum(axis=1).min()))
        return df
    return _load_from_csv(path)


def _load_from_csv(csv_path):
    """Legacy loader for the flat-string BCH dataset."""
    df = pd.read_csv(csv_path)

    h_matrices, g_matrices = [], []
    code_rates, densities, norm_deltas, norm_min_row_wts = [], [], [], []

    for _, row in df.iterrows():
        n, k, delta = int(row["n"]), int(row["k"]), row["delta"]
        H = np.array(list(row["H_sys"]), dtype=np.int8).reshape((n - k, n))
        G = np.array(list(row["G_sys"]), dtype=np.int8).reshape((k, n))
        h_matrices.append(H)
        g_matrices.append(G)
        code_rates.append(k / n)
        densities.append(H.mean())
        norm_deltas.append(delta / n)
        norm_min_row_wts.append(G.sum(axis=1).min() / n)

    df["H_matrix"] = h_matrices
    df["G_matrix"] = g_matrices
    df["code_rate"] = code_rates
    df["H_density"] = densities
    df["norm_delta"] = norm_deltas
    df["norm_min_row_wt"] = norm_min_row_wts
    return df