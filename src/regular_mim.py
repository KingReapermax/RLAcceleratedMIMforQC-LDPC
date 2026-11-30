import numpy as np
from ldpc import bposd_decoder


def run_classical_mim(code_series, max_decodes=40000, error_max=8, osd_order=4):
    """
    Classical MIM. Returns (iters, dt_final, dt_history).
    """
    n = int(code_series["n"])
    d_true = int(code_series["d_true"])
    G = code_series["G_matrix"]
    H = code_series["H_matrix"]

    d0 = 1
    d1 = int(np.sum(G, axis=1).min())
    dt = d1
    Amin = d1 + 0.5

    bpd = bposd_decoder(
        H, error_rate=0.1, max_iter=n,
        bp_method="ms", osd_method="osd_cs", osd_order=osd_order,
    )

    nb_iter = 0
    decode_count = 0    
    dt_history = [dt]

    if dt == d_true:
        return nb_iter, dt, dt_history, decode_count

    while decode_count < max_decodes:
        nb_iter += 1
        A = max(d0 - 0.5, 1.1)
        found_improvement = False

        while not found_improvement and A <= Amin - 1.0:
            for e in range(error_max, 0, -1):
                
                Y = np.full(n, -1.0)
                indices = np.random.choice(n, e, replace=False)
                random_weights = np.random.rand(e)
                chunks = (random_weights / np.sum(random_weights)) * A
                Y[indices] += chunks

                p = 1.0 / (1.0 + np.exp(2.0 * Y))
                r = (Y > 0).astype(int)
                syndrome = (H @ r) % 2
                bpd.update_channel_probs(p)
                error = bpd.decode(syndrome)  
                 
                decode_count += 1
                if(decode_count>=max_decodes):
                    break           

                word = (r + error) % 2
                wt = int(np.sum(word))

                if 0 < wt < dt:
                    dt = wt
                    found_improvement = True
            A += 1.0  # move A forward only after sweeping all e

        dt_history.append(dt)

        if found_improvement:
            Amin = A
            if dt == d_true:
                return nb_iter, dt, dt_history, decode_count

    return nb_iter, dt, dt_history, decode_count