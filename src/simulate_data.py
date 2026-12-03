"""Generate a synthetic, geo-level weekly marketing dataset with a KNOWN ground truth.

Because the true effect of every channel is set here, we can later check how well
Google Meridian recovers it ("parameter recovery"). Nothing in this dataset comes
from a real company.

Data-generating process (per geo g, week t):
    impressions[c]   = spend[c] / CPM[c] * 1000
    adstock[c]       = geometric adstock of impressions per capita (decay alpha[c])
    effect[c]        = beta[c] * hill(adstock[c]; ec[c], slope[c]) * population
    revenue          = baseline + trend + seasonality + promo + competitor
                       + sum_c effect[c] + noise

True ROI[c] = sum over geos and weeks of effect[c] / sum of spend[c].

Usage:
    python src/simulate_data.py            # writes data/simulated_mmm.csv and data/ground_truth.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
N_GEOS = 20
N_WEEKS = 156  # three years of weekly data
START_DATE = "2023-01-02"


@dataclass(frozen=True)
class Channel:
    name: str
    weekly_budget: float  # average national spend per week
    cpm: float            # cost per 1000 impressions
    adstock_decay: float  # share of effect carried over to next week
    hill_ec: float        # half-saturation point (impressions per capita)
    hill_slope: float
    target_roi: float     # ground-truth ROI the simulation is calibrated to
    flighting: str        # "always_on" or "bursts"


CHANNELS = [
    Channel("TV", 60_000, 12.0, 0.70, 1.20, 1.5, 1.8, "bursts"),
    Channel("Search", 25_000, 30.0, 0.10, 0.25, 1.0, 3.5, "always_on"),
    Channel("Social", 30_000, 6.0, 0.35, 1.50, 1.2, 1.2, "always_on"),
    Channel("Display", 15_000, 3.0, 0.25, 2.00, 1.0, 0.6, "always_on"),
]


def geometric_adstock(x: np.ndarray, decay: float, max_lag: int = 8) -> np.ndarray:
    """Normalised geometric adstock along the last axis (time)."""
    weights = decay ** np.arange(max_lag + 1)
    weights /= weights.sum()
    out = np.zeros_like(x)
    for lag, w in enumerate(weights):
        out[..., lag:] += w * x[..., : x.shape[-1] - lag]
    return out


def hill(x: np.ndarray, ec: float, slope: float) -> np.ndarray:
    return 1.0 / (1.0 + (x / ec) ** (-slope))


def simulate(seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(START_DATE, periods=N_WEEKS, freq="W-MON")
    t = np.arange(N_WEEKS)

    geos = [f"Geo{g:02d}" for g in range(N_GEOS)]
    population = np.round(rng.lognormal(mean=12.5, sigma=0.6, size=N_GEOS), -2)
    pop_share = population / population.sum()

    # Controls ---------------------------------------------------------------
    season = 1 + 0.15 * np.sin(2 * np.pi * (t - 10) / 52)  # yearly cycle
    promo = (rng.random(N_WEEKS) < 0.12).astype(float)     # national promo weeks
    competitor = 1 + 0.1 * rng.standard_normal(N_WEEKS).cumsum() / np.sqrt(N_WEEKS)

    # Spend ----------------------------------------------------------------------
    spend = {}
    for ch in CHANNELS:
        if ch.flighting == "bursts":
            on = ((t // 6) % 2 == 0).astype(float)  # 6 weeks on, 6 weeks off
            national = ch.weekly_budget * 2 * on * rng.uniform(0.8, 1.2, N_WEEKS)
        else:
            national = ch.weekly_budget * season * rng.uniform(0.7, 1.3, N_WEEKS)
        geo_noise = rng.uniform(0.6, 1.4, size=(N_GEOS, N_WEEKS))
        spend[ch.name] = pop_share[:, None] * national[None, :] * geo_noise

    # Media effects (unscaled), then calibrate beta so ROI hits the target -------
    effects, true_params = {}, {}
    for ch in CHANNELS:
        impressions = spend[ch.name] / ch.cpm * 1000
        per_capita = impressions / population[:, None]
        response = hill(geometric_adstock(per_capita, ch.adstock_decay), ch.hill_ec, ch.hill_slope)
        raw = response * population[:, None]
        beta = ch.target_roi * spend[ch.name].sum() / raw.sum()
        effects[ch.name] = beta * raw
        true_params[ch.name] = {**asdict(ch), "beta": float(beta)}

    # Revenue --------------------------------------------------------------------
    base_per_capita = 0.25
    baseline = base_per_capita * population[:, None] * season[None, :] * (1 + 0.001 * t)[None, :]
    promo_effect = 0.08 * baseline * promo[None, :]
    competitor_effect = -0.05 * baseline * (competitor[None, :] - 1)
    media_total = sum(effects.values())
    noise = rng.normal(0, 0.02, size=(N_GEOS, N_WEEKS)) * baseline
    revenue = baseline + promo_effect + competitor_effect + media_total + noise

    # Long format, one row per geo-week ---------------------------------------
    rows = []
    for g, geo in enumerate(geos):
        for w, week in enumerate(weeks):
            row = {
                "geo": geo,
                "time": week.strftime("%Y-%m-%d"),
                "population": population[g],
                "revenue": round(float(revenue[g, w]), 2),
                "promo": promo[w],
                "competitor_index": round(float(competitor[w]), 4),
            }
            for ch in CHANNELS:
                s = spend[ch.name][g, w]
                row[f"{ch.name}_spend"] = round(float(s), 2)
                row[f"{ch.name}_impressions"] = round(float(s / ch.cpm * 1000), 0)
            rows.append(row)
    df = pd.DataFrame(rows)

    truth = {
        "description": "Ground truth used to generate data/simulated_mmm.csv",
        "seed": seed,
        "n_geos": N_GEOS,
        "n_weeks": N_WEEKS,
        "true_roi": {
            ch.name: round(float(effects[ch.name].sum() / spend[ch.name].sum()), 3) for ch in CHANNELS
        },
        "media_share_of_revenue": round(float(media_total.sum() / revenue.sum()), 3),
        "channels": true_params,
    }
    return df, truth


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "data"
    out.mkdir(exist_ok=True)
    df, truth = simulate()
    df.to_csv(out / "simulated_mmm.csv", index=False)
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    print(f"Wrote {len(df):,} rows to {out / 'simulated_mmm.csv'}")
    print("True ROI:", truth["true_roi"])
    print("Media share of revenue:", truth["media_share_of_revenue"])


if __name__ == "__main__":
    main()
