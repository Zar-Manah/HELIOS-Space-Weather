#!/usr/bin/env python3
"""HELIOS v4 local - Stage 1B: clean CME-ICME catalogue with explicit tiers.

The v3 catalogue labels 285 impacts as `inferred`: a shock inside [-120 h, -1 h]
with no Richardson & Cane association, chosen by maximum speed/width without a
kinematic penalty and without checking the source hemisphere.  That is how 37
Cycle-25 test events ended up with corr(log v, T) = +0.128 and 25 h MAE.

v4 keeps three explicit tiers:
  gold                : R&C association (transit measured from the shock).
  filtered_candidate  : inferred + front-side source + DBM residual gate +
                        kinematic sign check.  Kept for impact/apex only.
  reject              : every other inferred association.  Never trained on,
                        never evaluated.

Outputs
  data/processed/v4_catalog.parquet
  data/processed/v4_events.parquet
  results/v4_catalog_audit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import (AU_KM, PROC, RESULTS, dbm_transit_vec, load_sources,
                       load_targets, save_json)  # noqa: E402

DBM_W = 400.0
DBM_GAMMA = 2e-7


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    src = load_sources()
    tgt = load_targets()
    dup = [c for c in tgt.columns if c in src.columns and c != "cme_id"]
    d = src.merge(tgt.drop(columns=dup), on="cme_id", how="left")
    d["transit_hours"] = pd.to_numeric(d["transit_hours"], errors="coerce")

    tier = np.full(len(d), "none", dtype=object)
    gold = d["match_method"].eq("rc_list") & d["is_impact"].eq(1) & d["transit_hours"].notna()
    head = d["match_method"].eq("inferred") & d["is_impact"].eq(1) & d["transit_hours"].notna()

    t_dbm = dbm_transit_vec(
        d["v_lin"].values.astype(float),
        np.full(len(d), DBM_W),
        np.full(len(d), DBM_GAMMA),
    )
    d["t_dbm_filter"] = t_dbm
    res = d["transit_hours"].values - t_dbm
    tol = np.maximum(18.0, 0.25 * t_dbm)
    ballistic = AU_KM / (np.clip(d["v_lin"].values.astype(float), 50.0, None) * 3600.0)
    front = (d["has_position"].eq(1) & (d["src_lon"].abs() <= 75.0)).values
    dbm_ok = np.isfinite(t_dbm) & (np.abs(res) <= tol)
    kin_ok = d["transit_hours"].values >= 0.5 * ballistic

    accepted = head & front & dbm_ok & kin_ok
    tier[gold.values] = "gold"
    tier[accepted.values] = "filtered_candidate"
    tier[head.values & ~accepted.values] = "reject"
    d["eval_tier"] = tier
    d["tier_weight"] = np.where(tier == "gold", 1.0,
                                np.where(tier == "filtered_candidate", 0.75, 0.0))
    d["train_transit_ok"] = (tier == "gold")
    d["is_test"] = d["t_launch"] >= pd.Timestamp("2020-01-01")
    d["dbm_residual_h"] = res

    ev = d[d["is_impact"].eq(1)].copy()
    return d, ev


def audit(ev: pd.DataFrame) -> dict:
    out = {"tiers": ev["eval_tier"].value_counts().to_dict()}
    for name, sub in (("all", ev), ("test", ev[ev["is_test"]])):
        out[name] = {}
        for tier in ("gold", "filtered_candidate"):
            x = sub[sub["eval_tier"] == tier]
            if len(x) < 3:
                out[name][tier] = {"n": int(len(x))}
                continue
            corr = float(np.corrcoef(np.log(x["v_lin"].clip(lower=50)),
                                     x["transit_hours"])[0, 1])
            out[name][tier] = {
                "n": int(len(x)),
                "corr_logv_T": corr,
                "transit_mae_h": float(np.nanmean(np.abs(
                    x["transit_hours"] - x["t_dbm_filter"]))),
                "transit_median_h": float(x["transit_hours"].median()),
            }
    # sign check on the retained return cohort
    ret = ev[ev["eval_tier"].isin(["gold", "filtered_candidate"])]
    out["retained_corr_logv_T"] = float(np.corrcoef(
        np.log(ret["v_lin"].clip(lower=50)), ret["transit_hours"])[0, 1])
    out["rejected_test"] = int(((ev["eval_tier"] == "reject") & ev["is_test"]).sum())
    return out


def main() -> None:
    d, ev = build()
    d.to_parquet(PROC / "v4_catalog.parquet", index=False)
    ev.to_parquet(PROC / "v4_events.parquet", index=False)
    a = audit(ev)
    save_json(RESULTS / "v4_catalog_audit.json", a)
    print(json.dumps(a, indent=2))
    print(f"[V4] rows={len(d)} impacts={len(ev)} "
          f"train={int((~ev.is_test).sum())} test={int(ev.is_test.sum())}")


if __name__ == "__main__":
    main()
