"""Held-out-station forecast (paper Section 4.4.5): predict a station's 2025 index using
only OTHER stations' observations (dated before the target month), coordinates, block and
calendar features. The held-out station's own history is never used.

Stations are keyed by Block|Location. Coordinates come from src/data/locations_geocoded_98.csv
(a fixed input; most positions are approximate block offsets). Stations without
coordinates are left out of this analysis and listed in the output.
Outputs: reproducibility_results/heldout_station_forecast.csv (+ _predictions.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "reproducibility_results"
CUT = (2025 - 2022) * 12 + 1  # month index of January 2025
F = ["idw_all", "idw_recent", "recent_mean", "blk_recent", "lat", "lon", "month", "t"]


def feats(row, pool):
    """Features for one target row from other stations' observations strictly before it."""
    p = pool[(pool.Station != row.Station) & (pool.t < row.t)]
    if p.empty:
        return None
    w = 1 / ((p.Latitude - row.Latitude) ** 2 + (p.Longitude - row.Longitude) ** 2 + 1e-4)
    rec = p[p.t >= row.t - 3]
    r = rec if len(rec) else p
    wr = 1 / ((r.Latitude - row.Latitude) ** 2 + (r.Longitude - row.Longitude) ** 2 + 1e-4)
    same_block = r[r.Block == row.Block]
    return dict(idw_all=np.average(p.WQI_mean, weights=w), idw_recent=np.average(r.WQI_mean, weights=wr),
                recent_mean=r.WQI_mean.mean(), blk_recent=(same_block.WQI_mean.mean() if len(same_block) else r.WQI_mean.mean()),
                lat=row.Latitude, lon=row.Longitude, month=row.Month, t=row.t)


def main() -> None:
    m = pd.read_csv(ROOT / "src/data/monthly_wqi_parameter_dataset.csv")
    g = pd.read_csv(ROOT / "src/data/locations_geocoded_98.csv")[["Block", "Location", "Latitude", "Longitude"]]
    m = m.merge(g, on=["Block", "Location"], how="left")
    m["Station"] = m.Block + "|" + m.Location
    missing = sorted(m.loc[m.Latitude.isna(), "Station"].unique())
    m = m.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)
    m["t"] = (m.Year - 2022) * 12 + m.Month
    print("stations without coordinates (left out):", missing)

    preds = []
    for station in sorted(m.loc[m.t >= CUT, "Station"].unique()):
        pool = m[m.Station != station]
        train = pd.DataFrame([dict(f, y=r.WQI_mean) for _, r in pool[pool.t < CUT].iterrows()
                              if (f := feats(r, pool[pool.t < CUT])) is not None])
        test = pd.DataFrame([dict(f, y=r.WQI_mean, Date=f"{int(r.Year)}-{int(r.Month):02d}-01") for _, r in m[(m.Station == station) & (m.t >= CUT)].iterrows()
                             if (f := feats(r, pool[pool.t < r.t])) is not None])
        if test.empty:
            continue
        out = pd.DataFrame({"Station": station, "Date": test.Date, "y": test.y, "IDW_recent": test.idw_recent,
                            "MeanOthers": test.recent_mean, "TrainMean": train.y.mean()})
        for name, model in [("Ridge", Ridge(1.0)),
                            ("GB", GradientBoostingRegressor(random_state=42, n_estimators=100, max_depth=2)),
                            ("RF", RandomForestRegressor(200, min_samples_leaf=3, random_state=42))]:
            out[name] = model.fit(train[F], train.y).predict(test[F])
        preds.append(out)
    P = pd.concat(preds, ignore_index=True)
    print("held-out rows", len(P), "stations", P.Station.nunique())

    groups = [np.where(P.Station.to_numpy() == s)[0] for s in P.Station.unique()]
    rng = np.random.default_rng(42)
    tab = []
    for c in ["TrainMean", "MeanOthers", "IDW_recent", "Ridge", "GB", "RF"]:
        se = (P.y - P[c]).to_numpy() ** 2
        b = [np.sqrt(se[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])].mean()) for _ in range(2000)]
        tab.append(dict(model=c, rmse=np.sqrt(se.mean()), ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5),
                        mae=np.abs(P.y - P[c]).mean(), n_rows=len(P), n_stations=P.Station.nunique(),
                        stations_without_coordinates="; ".join(missing)))
    T = pd.DataFrame(tab)
    print(T.round(2).to_string(index=False))
    T.to_csv(OUT / "heldout_station_forecast.csv", index=False)
    P.to_csv(OUT / "heldout_station_forecast_predictions.csv", index=False)


if __name__ == "__main__":
    main()
