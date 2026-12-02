"""Global physical metrics on the Level-1 box (Section 3.5, Appendix D).

    Q_out = int 4 pi kappa I_b dV - int kappa G dV
    chi_R = Q_out / Q_chem
    R_E   = | oint q_rad . n dS - int div q_rad dV |
"""
import numpy as np
import scipy
from utils import NS

_GEOM_CACHE = {}


def _face_geometry(gx, gy, gz):
    """Boundary mask, n . dAve_k of the 16 directions and cell-face area of each face."""
    key = (gx.size, float(gx.min()), float(gz.max()))
    if key in _GEOM_CACHE:
        return _GEOM_CACHE[key]
    n_theta = n_phi = 2
    dth, dph = np.pi / n_theta, np.pi / (2.0 * n_phi)
    ts = [(2 * n + 1) * dth / 2 for n in range(n_theta)]
    ps = [(2 * m + 1) * dph / 2 for m in range(4 * n_phi)]
    P, T = np.meshgrid(ps, ts)
    P, T = P.ravel(), T.ravel()
    lat = 0.5 * dth - 0.25 * (np.sin(2 * T + dth) - np.sin(2 * T - dth))
    D = np.stack([2 * np.sin(P) * np.sin(dph / 2) * lat,          # x = sin(theta) sin(phi)
                  2 * np.cos(P) * np.sin(dph / 2) * lat,          # y = sin(theta) cos(phi)
                  0.5 * dph * np.sin(2 * T) * np.sin(dth)], 1)    # z = cos(theta)
    g = (gx, gy, gz)
    d = [abs(np.diff(np.unique(c))[0]) for c in g]
    faces = []
    for axis, side, n_hat in ((2, "min", (0, 0, -1)), (2, "max", (0, 0, 1)),
                              (0, "min", (-1, 0, 0)), (0, "max", (1, 0, 0)),
                              (1, "min", (0, -1, 0)), (1, "max", (0, 1, 0))):
        c = g[axis]
        msk = np.isclose(c, c.min() if side == "min" else c.max(), atol=1e-6)
        tang = [i for i in range(3) if i != axis]
        faces.append((msk, D @ np.array(n_hat, float), d[tang[0]] * d[tang[1]]))
    _GEOM_CACHE[key] = faces
    return faces


def surface_flux(I, gx, gy, gz, ns=NS):
    """Net radiative flux (W) through the box faces per snapshot; I: (N, 16*n), direction-major."""
    I_rs = I.reshape(len(I), ns, gx.size)
    total = np.zeros(len(I))
    for msk, w, dA in _face_geometry(gx, gy, gz):
        total += dA * np.einsum("nkp,k->n", I_rs[:, :, msk], w)
    return total


def energy_terms(I_pred, I_true, G_pred, G_true, T4, kappa, grid_x, grid_y, grid_z, chunk=32):
    """Per-snapshot surface flux, emission and absorption (W); T4 = T^4."""
    gx, gy, gz = grid_x.ravel(), grid_y.ravel(), grid_z.ravel()
    ux, uy, uz = np.unique(gx), np.unique(gy), np.unique(gz)
    dV = abs(ux[1] - ux[0]) * abs(uy[1] - uy[0]) * abs(uz[1] - uz[0])
    qnet_pred = np.concatenate([surface_flux(I_pred[s:s + chunk], gx, gy, gz) for s in range(0, len(I_pred), chunk)])
    qnet_true = np.concatenate([surface_flux(I_true[s:s + chunk], gx, gy, gz) for s in range(0, len(I_true), chunk)])
    I_b = scipy.constants.Stefan_Boltzmann * T4 / np.pi
    qems = np.sum(4 * kappa * I_b * np.pi, axis=-1) * dV
    return dict(qnet_pred=qnet_pred, qnet_true=qnet_true, qems=qems,
                qabs_pred=np.sum(kappa * G_pred, axis=-1) * dV, qabs_true=np.sum(kappa * G_true, axis=-1) * dV)


def summarize_energy(terms, Q_chem):
    """Mean Q_out, chi_R, their relative errors, and R_E (W) over the snapshots."""
    src_p = terms["qems"] - terms["qabs_pred"]
    src_t = terms["qems"] - terms["qabs_true"]
    return dict(
        Qout_pred=float(src_p.mean()), Qout_true=float(src_t.mean()),
        eps_Qout=float(abs(src_p.mean() - src_t.mean()) / abs(src_t.mean())),
        chiR_pred=float(np.mean(src_p / Q_chem)), chiR_true=float(np.mean(src_t / Q_chem)),
        eps_chiR=float(abs(np.mean(src_p / Q_chem) - np.mean(src_t / Q_chem)) / abs(np.mean(src_t / Q_chem))),
        RE_pred=float(abs(np.mean(terms["qnet_pred"] - src_p))),
        RE_ref=float(abs(np.mean(terms["qnet_true"] - src_t))),
    )


def analyze_energy(I_pred, I_true, G_pred, G_true, T_true, kappa_true, grid_x, grid_y, grid_z, Q_chem=4.5e4, name_suffix=""):
    """Print Q_out, chi_R and R_E of the prediction and the reference."""
    terms = energy_terms(I_pred, I_true, G_pred, G_true, T_true, kappa_true, grid_x, grid_y, grid_z)
    r = summarize_energy(terms, Q_chem)
    print("=" * 60)
    print(f"ENERGY ANALYSIS {name_suffix} ({len(I_pred)} snapshots, Q_chem = {Q_chem:.4e} W)")
    print(f"  Q_out      predicted {r['Qout_pred']:.4e} W, reference {r['Qout_true']:.4e} W, eps_Qout = {100 * r['eps_Qout']:.2f}%")
    print(f"  chi_R      predicted {100 * r['chiR_pred']:.2f}%, reference {100 * r['chiR_true']:.2f}%, eps_chiR = {100 * r['eps_chiR']:.2f}%")
    print(f"  R_E        predicted {r['RE_pred'] / 1e3:.2f} kW, reference {r['RE_ref'] / 1e3:.2f} kW")
    print("=" * 60)
    return r
