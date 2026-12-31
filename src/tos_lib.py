"""Shared utilities for ToS regression from cine LV myocardium masks."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, center_of_mass

N_SECT, T_STD = 126, 25
TOS_FLOOR = 17.0  # first DENSE frame (ms); sectors at the floor are not late-activated


def load_dataset(path):
    d = np.load(path, allow_pickle=True)
    masks, tos, groups, nfr = [], [], [], []
    for r in d:
        m = r['cine_lv_myo_masks_cropped'].astype(np.float32)  # bool -> {0,1}
        nfr.append(m.shape[2])
        masks.append(m); tos.append(r['TOS'].astype(np.float32)); groups.append(r['patient_id'])
    return masks, np.stack(tos), np.array(groups), np.array(nfr)


def pad_frames(m, T=T_STD):
    """Original pipeline: zero-pad missing frames at the end."""
    return np.pad(m, ((0, 0), (0, 0), (0, T - m.shape[2])))


def resample_frames(m, T=T_STD):
    """Corrected pipeline: linearly resample the cardiac cycle to T frames."""
    t0 = m.shape[2]
    if t0 == T:
        return m
    src = np.linspace(0, t0 - 1, T)
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, t0 - 1); w = (src - lo)[None, None, :]
    return ((1 - w) * m[:, :, lo] + w * m[:, :, hi] > 0.5).astype(np.float32)


def build_volume(masks, mode='resample', scale=1.0):
    f = resample_frames if mode == 'resample' else pad_frames
    return np.stack([f(m) for m in masks]).astype(np.float32) * scale  # (N,80,80,T)


def polar_features(vol, n_sect=N_SECT, smooth=2.0):
    """Per-sector wall thickness and mid-wall radius over time.
    vol: (N,H,W,T) binary. Returns (N, n_sect, T, 2)."""
    N, H, W, T = vol.shape
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.zeros((N, n_sect, T, 2), np.float32)
    for i in range(N):
        cy, cx = center_of_mass(vol[i, :, :, 0] > 0)  # ring centroid = LV centre
        ang = (np.arctan2(-(yy - cy), xx - cx) % (2 * np.pi))
        rad = np.hypot(yy - cy, xx - cx)
        b = np.minimum((ang / (2 * np.pi) * n_sect).astype(int), n_sect - 1)
        for t in range(T):
            m = vol[i, :, :, t] > 0
            if not m.any():
                out[i, :, t] = out[i, :, t - 1]; continue
            bb, rr = b[m], rad[m]
            cnt = np.bincount(bb, minlength=n_sect).astype(np.float32)
            rsum = np.bincount(bb, weights=rr, minlength=n_sect)
            rmax = np.zeros(n_sect); rmin = np.full(n_sect, 1e3)
            np.maximum.at(rmax, bb, rr); np.minimum.at(rmin, bb, rr)
            thick = np.where(cnt > 0, rmax - rmin + 1, np.nan)
            mid = np.where(cnt > 0, rsum / np.maximum(cnt, 1), np.nan)
            for k, v in enumerate((thick, mid)):
                v = _fill_circ(v)
                out[i, :, t, k] = gaussian_filter1d(v, smooth, mode='wrap')
    return out


def _fill_circ(v):
    if np.isnan(v).all():
        return np.zeros_like(v)
    idx = np.arange(len(v)); ok = ~np.isnan(v)
    return np.interp(idx, idx[ok], v[ok], period=len(v))


def relative_strain(pf):
    """Thickening (radial strain proxy) and inward displacement relative to frame 0."""
    th, r = pf[..., 0], pf[..., 1]
    strain = (th - th[:, :, :1]) / np.maximum(th[:, :, :1], 1.0)
    disp = (r[:, :, :1] - r) / np.maximum(r[:, :, :1], 1.0)
    return np.stack([strain, disp], -1).astype(np.float32)


# ---------------- metrics ----------------
def metrics(y, p, thr=18.0):
    err = p - y
    mae = np.abs(err).mean(); rmse = np.sqrt((err ** 2).mean())
    ss_res = (err ** 2).sum(); ss_tot = ((y - y.mean()) ** 2).sum()
    r_curve = np.nanmean([np.corrcoef(a, b)[0, 1] if np.std(b) > 1e-6 and np.std(a) > 1e-6 else np.nan
                          for a, b in zip(y, p)])
    lma_t, lma_p = y > thr, p > thr
    tp = (lma_t & lma_p).sum(); fp = (~lma_t & lma_p).sum(); fn = (lma_t & ~lma_p).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    acc = (lma_t == lma_p).mean()
    peak_err = np.abs(y.max(1) - p.max(1)).mean()
    return dict(MAE=mae, RMSE=rmse, R2=1 - ss_res / ss_tot, CurveR=r_curve,
                LMA_Acc=acc, LMA_F1=f1, PeakErr=peak_err)


def per_sample_mae(y, p):
    return np.abs(p - y).mean(1)


def timing_maps(pf, shift=60, sigma=1.5, sys_frames=12):
    """Aligned per-sector mechanics maps: time-to-peak and peak value of thickening/inward motion."""
    rs = relative_strain(pf)
    x = gaussian_filter1d(rs, sigma, axis=2)[:, :, :sys_frames]
    ttp = np.argmax(x, axis=2).astype(np.float32)          # (N,S,2)
    pk = x.max(2)
    feats = np.concatenate([ttp, pk], -1)                 # (N,S,4)
    return np.roll(feats, shift, axis=1)


def global_features(vol, pf):
    """Slice-level descriptors: myocardial area, cavity size change, thickening dispersion."""
    area = vol.sum((1, 2))                                  # (N,T)
    mid = pf[..., 1].mean(1)                                # mean radius over sectors (N,T)
    th = pf[..., 0].mean(1)
    rs = relative_strain(pf)
    ttp = np.argmax(gaussian_filter1d(rs[..., 1], 1.5, axis=2)[:, :, :12], 2)
    f = [area[:, 0], area.std(1), mid[:, 0], (mid[:, 0] - mid.min(1)) / mid[:, 0], th[:, 0], th.max(1) / th[:, 0],
         ttp.std(1), np.percentile(ttp, 90, 1) - np.percentile(ttp, 10, 1), rs[..., 0].max(2).std(1)]
    return np.stack(f, 1).astype(np.float32)
