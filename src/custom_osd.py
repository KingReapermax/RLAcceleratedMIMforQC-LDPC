import numpy as np

def custom_osd(G, H, code_word):
    original_codeword = code_word.copy()

    indices = list(range(len(code_word)))
    combined = list(zip(original_codeword, indices))

    # Sort by absolute reliability
    sorted_combined = sorted(combined, key=lambda x: abs(x[0]), reverse=True)
    new_order = [x[1] for x in sorted_combined]
    sorted_code = [x[0] for x in sorted_combined]
    
    # Permute G
    G_ = G[:, new_order]

    # Gauss-Jordan Elimination over GF(2)
    independent_columns = []
    rank = 0
    G_ = np.asarray(G_, dtype=np.uint8) & 1

    for col_idx in range(G_.shape[1]):
        if rank == G_.shape[0]:
            break

        # Find a pivot in the remaining rows
        pivot_rows = np.flatnonzero(G_[rank:, col_idx])
        if pivot_rows.size == 0:
            continue

        pivot_row = rank + pivot_rows[0]

        # Swap the pivot row into position
        if pivot_row != rank:
            G_[[rank, pivot_row], :] = G_[[pivot_row, rank], :]

        # Eliminate entries below AND above the pivot over GF(2)
        for row_idx in range(G_.shape[0]):
            if row_idx != rank and G_[row_idx, col_idx]:
                G_[row_idx, col_idx:] ^= G_[rank, col_idx:]

        independent_columns.append(col_idx)
        rank += 1

        if rank == int(G.shape[0]): # Ensure we match k rows
            break

    if rank < int(G.shape[0]):
        raise ValueError("G_ does not contain k linearly independent columns")

    independent_columns = np.asarray(independent_columns)

    # Extract the Most Reliable Basis (MRB) using the sorted analog values
    mrb = np.array([0 if sorted_code[x] <= 0 else 1 for x in range(len(sorted_code)) if x in independent_columns])

    # Generate the OSD-0 Candidate Codeword
    ans = (mrb @ G_) % 2

    # De-permute the codeword back to the original index order
    new_combined = list(zip(ans, new_order))
    combined = sorted(new_combined, key=lambda x: x[1])
    ans_ = [x[0] for x in combined]

    return np.array(ans_)