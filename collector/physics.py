"""Single source of truth for the plasma diagnostics that appear in more than
one dataset builder.

Why this module exists
----------------------
The expected proton temperature T_exp was written out by hand in four places
(``build_icme_dataset.py``, ``build_icme_dataset_full.py``,
``build_icme_v4_features.py`` and ``bench/diagnose_missed.py``) and all four
carried the same two mistakes:

1. **Missing the 10^3 scale.**  Lopez (1987) / Richardson & Cane give T_exp in
   kelvin, so the fit ``(0.031 v - 5.1)^2`` has to be multiplied by 10^3.  The
   code returned ``T / (0.031 v - 5.1)^2``, i.e. ``1e3 * T / T_exp``.  Dividing
   that by 1e4 to build ``Tratio`` then left the ratio a full decade low: the
   measured median was log10 = -0.947 instead of ~0.  That is not cosmetic --
   every "temperature depression" feature was reading ~0.11 where it should
   read ~1.0, and the ``Tratio > 0.6`` filter in ``diagnose_missed.py`` was
   really asking for ``T / T_exp > 6``.

2. **Missing the high-speed branch.**  The quadratic fit is only valid below
   ~500 km/s.  Above it the slope changes and the quadratic turns over, so fast
   wind was assigned an expected temperature that falls with speed.

Both branches are clamped away from zero so the ratio stays finite: the
quadratic has a root at v = 164.5 km/s, and OMNI does contain samples there.

This module is imported by every builder so the formula cannot drift again.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "t_exp_kelvin",
    "tratio",
    "proton_entropy",
    "alfvenicity",
    "clean_omni_sentinels",
    "sentinel_report",
    "alfven_speed",
    "mach_alfven",
    "newell_coupling",
    "plasma_ratios_5min",
]

# Boltzmann constant (J/K) and proton mass (kg), the exact values the live
# builder has always used for the thermal speed.
K_B = 1.380649e-23
M_P = 1.67262192e-27

# ---------------------------------------------------------------------------
# OMNI fill values
# ---------------------------------------------------------------------------
# NASA OMNI marks missing data with specific magic numbers, and the old filter
# (``df[col].abs() > hi``) missed three of them because the comparison was
# strict and the fill sat just *below* the limit:
#
#     T            = 9999999.0   vs  hi = 1e7    -> 9999999 > 1e7 is False
#     Pressure     = 99.99       vs  hi = 100    -> False
#     Mgs_mach_num = 99.9        vs  hi = 100    -> False
#
# The consequence was not cosmetic.  In icme_dataset_nguyen_v6.npz, T and
# Pressure had nan = 0.000 while flow_speed had nan = 0.074: every missing
# temperature became 10 million kelvin, which poisoned Tratio (max +2.75),
# entropy_p (max 18.46) and T_std_36 (p95 437.9, max 510.9).
#
# The rules below use >= against the exact fill and a positivity bound, and
# they are deliberately far away from any physically real value: |B| reaches
# ~120 nT in the May 2024 storm, V reaches ~1200 km/s, Pdyn ~50 nPa.  Nothing
# real comes within a factor of five of these thresholds.
SENTINEL_RULES = {
    # column: (kind, threshold)
    "T": ("ge", 9.9e6),
    "Pressure": ("ge", 99.0),
    "Mgs_mach_num": ("ge", 99.0),
    "Mach_num": ("ge", 990.0),
    "Beta": ("ge", 990.0),
    "proton_density": ("ge", 990.0),
    "F": ("abs_ge", 999.0),
    "BX_GSE": ("abs_ge", 999.0),
    "BY_GSE": ("abs_ge", 999.0),
    "BZ_GSE": ("abs_ge", 999.0),
    "BY_GSM": ("abs_ge", 999.0),
    "BZ_GSM": ("abs_ge", 999.0),
    "RMS_SD_B": ("abs_ge", 999.0),
    "RMS_SD_fld_vec": ("abs_ge", 999.0),
    "E": ("abs_ge", 999.0),
    "flow_speed": ("abs_ge", 9999.0),
    "Vx": ("abs_ge", 9999.0),
    "Vy": ("abs_ge", 9999.0),
    "Vz": ("abs_ge", 9999.0),
}

POSITIVE = ("T", "Pressure", "Mgs_mach_num", "Mach_num", "proton_density", "flow_speed")


def clean_omni_sentinels(df):
    """Replace OMNI fill values with NaN, in place, and return the frame.

    Single source of truth: the three dataset builders all call this instead of
    carrying their own copy of the threshold table.
    """
    import numpy as np

    for col, (kind, thr) in SENTINEL_RULES.items():
        if col not in df.columns:
            continue
        x = df[col]
        if kind == "ge":
            bad = x >= thr
        elif kind == "abs_ge":
            bad = x.abs() >= thr
        else:  # pragma: no cover - defensive
            raise ValueError(kind)
        df.loc[bad, col] = np.nan
    for col in POSITIVE:
        if col in df.columns:
            df.loc[df[col] <= 0, col] = np.nan
    return df


def sentinel_report(df) -> dict:
    """NaN fraction per column, for the assertion that catches a silent fill."""
    return {c: float(df[c].isna().mean()) for c in df.columns if c in SENTINEL_RULES}


def alfven_speed(b_nt, n_cm3):
    """Alfven speed in km/s: v_A = 21.8 * B[nT] / sqrt(Np[cm^-3])."""
    import numpy as np

    b = np.asarray(b_nt, dtype=np.float64)
    n = np.maximum(np.asarray(n_cm3, dtype=np.float64), 0.05)
    return 21.8 * b / np.sqrt(n)


def mach_alfven(v_kms, b_nt, n_cm3):
    """Alfven Mach number of the bulk flow."""
    import numpy as np

    va = alfven_speed(b_nt, n_cm3)
    return np.asarray(v_kms, dtype=np.float64) / np.maximum(va, 1e-3)


def plasma_ratios_5min(b_nt, n_cm3, t_k):
    """The three plasma/field ratios of the RTSW-native contract.

    Single source of truth for ``v_alfven``, ``beta_plasma`` and ``b_over_np``
    as the live builder has always computed them (``bench/live_features.py``
    ``native12`` / ``omni_derived``):

        v_alfven   = 21.8 * B[nT] / sqrt(Np[cm^-3])       Np > 0, range (1, 500)
        beta_plasma= 2e-6 Np w^2 / (B^2 / 2513)           B > 0.5, range (1e-4, 100)
        b_over_np  = B / Np                               Np > 0.5, range (0, 50)

    with ``w = sqrt(2 k_B T / m_p) / 1000`` km/s.  Out-of-range samples are
    NaN, never clipped: the training grid treats them as absent.  The legacy
    ``alfven_speed`` is deliberately untouched (it floors the density at 0.05
    and is used by ``alfvenicity`` / ``mach_alfven``).

    Returns a DataFrame with those three columns, indexed like ``b_nt`` when a
    Series is passed.
    """
    import numpy as np
    import pandas as pd

    index = getattr(b_nt, "index", None)
    b = np.asarray(b_nt, dtype=np.float64)
    n = np.asarray(n_cm3, dtype=np.float64)
    t = np.asarray(t_k, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.sqrt(2.0 * K_B * np.maximum(t, 0.0) / M_P) / 1000.0
        va = 21.8 * b / np.sqrt(n)
        beta = (2e-6 * n * w ** 2) / (b ** 2 / 2513.0)
        bon = b / n
    va = np.where((n > 0.0) & (va >= 1.0) & (va <= 500.0), va, np.nan)
    beta = np.where((b > 0.5) & (beta >= 1e-4) & (beta <= 100.0), beta, np.nan)
    bon = np.where((n > 0.5) & (bon >= 0.0) & (bon <= 50.0), bon, np.nan)
    return pd.DataFrame({"v_alfven": va, "beta_plasma": beta, "b_over_np": bon},
                        index=index)


def newell_coupling(v_kms, b_perp_nt, clock_angle_rad):
    """Newell et al. (2007) dayside reconnection proxy, in SI-ish units.

    ``dPhi/dt = V^(4/3) * B_perp^(2/3) * sin(theta_c / 2)^(8/3)``

    It is the coupling function that best predicts Dst response, which is why
    layer 5 consumes it directly.
    """
    import numpy as np

    v = np.maximum(np.asarray(v_kms, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(b_perp_nt, dtype=np.float64), 0.0)
    s = np.abs(np.sin(np.asarray(clock_angle_rad, dtype=np.float64) / 2.0))
    return v ** (4.0 / 3.0) * b ** (2.0 / 3.0) * s ** (8.0 / 3.0)



def t_exp_kelvin(v: np.ndarray) -> np.ndarray:
    """Expected proton temperature (K) for a given bulk speed (km/s).

    Piecewise fit of Lopez (1987), as used by Richardson & Cane (1995) and by
    every ICME identification scheme since:

        v <  500 km/s :  T_exp = 1e3 * (0.031 v - 5.1)^2
        v >= 500 km/s :  T_exp = 1e3 * (0.51  v - 142)

    Both branches are floored so the result is strictly positive: the quadratic
    is zero at 164.5 km/s and the linear branch at 278.4 km/s (never reached,
    it only applies above 500).
    """
    v = np.asarray(v, dtype=np.float64)
    slow = 1e3 * np.maximum(0.031 * v - 5.1, 0.5) ** 2
    fast = 1e3 * np.maximum(0.51 * v - 142.0, 5.0)
    return np.where(v < 500.0, slow, fast)


def tratio(v: np.ndarray, t_kelvin: np.ndarray) -> np.ndarray:
    """log10(T / T_exp): ~0 for ordinary wind, clearly negative inside ICMEs."""
    t = np.asarray(t_kelvin, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = t / t_exp_kelvin(v)
        return np.log10(np.clip(ratio, 1e-3, 1e3))


def proton_entropy(n_cm3: np.ndarray, t_kelvin: np.ndarray) -> np.ndarray:
    """Specific proton entropy proxy ln(T / n^(2/3)), dimensionless.

    Constant along an adiabatic expansion, so it separates plasma that has been
    heated at the shock (entropy jump) from plasma that is merely compressed.
    """
    n = np.asarray(n_cm3, dtype=np.float64)
    t = np.asarray(t_kelvin, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(np.clip(t, 1e3, 1e7)) - (2.0 / 3.0) * np.log(np.clip(n, 1e-3, 1e3))


def alfvenicity(vx, vy, vz, bx, by, bz, np_cm3, window: int = 36):
    """Normalised cross helicity sigma_c over a trailing window.

    sigma_c = 2 <dv . db_A> / (<|dv|^2> + <|db_A|^2>), where the magnetic
    fluctuation is converted to velocity units with the **real** Alfven speed
    ``v_A = 21.8 B / sqrt(Np)`` at each sample -- not a fixed factor.  The
    density dependence matters: the same 5 nT wiggle is a very different
    Alfvenic amplitude in a 2 cm^-3 versus a 20 cm^-3 stream.

    What the sign means (the earlier docstring had this backwards): values near
    |sigma_c| ~ 1 mean the fluctuations are Alfven waves, and that is the
    signature of the **ambient fast wind from coronal holes (HSS)**.  Magnetic
    clouds show *low* Alfvenicity, |sigma_c| ~ 0, because their field is a
    coherent rotation rather than a wave train.  A model that reads high
    Alfvenicity as "ICME" is reading it exactly wrong.

    Returns a pandas Series aligned with the input index.
    """
    import pandas as pd

    dvx = pd.Series(vx).diff()
    dvy = pd.Series(vy).diff()
    dvz = pd.Series(vz).diff()
    dbx = pd.Series(bx).diff()
    dby = pd.Series(by).diff()
    dbz = pd.Series(bz).diff()

    # convert each magnetic perturbation to velocity units with the local v_A
    bmag = np.sqrt(pd.Series(bx) ** 2 + pd.Series(by) ** 2 + pd.Series(bz) ** 2)
    scale = alfven_speed(bmag.to_numpy(), np_cm3) / np.maximum(bmag.to_numpy(), 1e-6)
    scale = pd.Series(scale, index=bmag.index).replace([np.inf, -np.inf], np.nan).ffill()

    dbx = dbx * scale
    dby = dby * scale
    dbz = dbz * scale

    dot = dvx * dbx + dvy * dby + dvz * dbz
    e_dv = dvx**2 + dvy**2 + dvz**2
    e_db = dbx**2 + dby**2 + dbz**2

    num = 2.0 * dot.rolling(window, min_periods=window // 3).mean()
    den = e_dv.rolling(window, min_periods=window // 3).mean() + e_db.rolling(
        window, min_periods=window // 3
    ).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (num / den.clip(lower=1e-6)).clip(-1.0, 1.0)
