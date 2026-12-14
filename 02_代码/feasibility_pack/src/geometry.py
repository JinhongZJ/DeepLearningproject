import numpy as np


def _projection_residual(A, B, rcond=1e-7):
    # ||(I-P_A)B||_F^2 / ||B||_F^2 using least squares; stable for small toy matrices.
    if np.linalg.norm(B) == 0:
        return 0.0
    coef, *_ = np.linalg.lstsq(A, B, rcond=rcond)
    resid = B - A @ coef
    return float(np.sum(resid * resid) / (np.sum(B * B) + 1e-12))


def pair_geometry(Y, Z):
    rows = []
    for i in range(Y.shape[0]):
        y, z = Y[i].astype(np.float64), Z[i].astype(np.float64)
        denom = np.sum(y*y) + np.sum(z*z) + 1e-12
        discrepancy = float(np.sum((y-z)**2) / denom)
        innovation = _projection_residual(y, z)
        add = y + z
        separate = np.concatenate([y, z], axis=1)
        # Fraction of the separate representation not recoverable from Y+Z.
        fusion_loss = _projection_residual(add, separate)
        rank_y = int(np.linalg.matrix_rank(y))
        rank_sep = int(np.linalg.matrix_rank(separate))
        rank_add = int(np.linalg.matrix_rank(add))
        rows.append({
            "pair": i,
            "discrepancy": discrepancy,
            "innovation_residual": innovation,
            "fusion_loss_residual": fusion_loss,
            "rank_y": rank_y,
            "rank_separate": rank_sep,
            "rank_add": rank_add,
            "delta_innovation_rank": rank_sep - rank_y,
            "delta_fusion_rank": rank_sep - rank_add,
        })
    return rows
