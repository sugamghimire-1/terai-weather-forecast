"""Terai temperature predictor.

Trains on NASA POWER daily history (free, no key), predicts max/min
temperature for the next 1-5 days, and compares with the OpenWeatherMap
5-day forecast if OPENWEATHER_API_KEY is set (env var or .env file).

Usage:  python predict.py [city]     e.g. python predict.py nepalgunj
"""
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

CITIES = {
    "bhairahawa": (27.5059, 83.4166),
    "nepalgunj": (28.0500, 81.6167),
    "dhangadhi": (28.6833, 80.6000),
    "biratnagar": (26.4525, 87.2718),
    "janakpur": (26.7288, 85.9263),
    "birgunj": (27.0104, 84.8770),
    "bharatpur": (27.6833, 84.4333),
}
HORIZON = 5          # days ahead
LAGS = 7             # days of history used as input
HERE = Path(__file__).parent


def load_history(city, lat, lon):
    cache = HERE / f"data_{city}.csv"
    if cache.exists() and date.fromtimestamp(cache.stat().st_mtime) == date.today():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    end = date.today().strftime("%Y%m%d")
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           "?parameters=T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M&community=AG"
           f"&latitude={lat}&longitude={lon}&start=20000101&end={end}&format=JSON")
    print("Downloading NASA POWER history ...")
    p = requests.get(url, timeout=120).json()["properties"]["parameter"]
    df = pd.DataFrame(p)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.replace(-999, np.nan).dropna()
    df.columns = ["tmax", "tmin", "rain", "rh"]
    df.to_csv(cache)
    return df


def make_features(df):
    X = pd.DataFrame(index=df.index)
    for col in ["tmax", "tmin", "rain", "rh"]:
        for k in range(LAGS):
            X[f"{col}_{k}"] = df[col].shift(k)       # k=0 is "today"
    doy = df.index.day_of_year
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return X


def openmeteo_forecast(lat, lon):
    """Free forecast API, no key needed. past_days covers the NASA data lag."""
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon, "timezone": "Asia/Kathmandu",
            "daily": "temperature_2m_max,temperature_2m_min",
            "past_days": 3, "forecast_days": 7}, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"Open-Meteo error: {e}")
        return None
    d = r.json()["daily"]
    return pd.DataFrame({"openmeteo_max": d["temperature_2m_max"],
                         "openmeteo_min": d["temperature_2m_min"]},
                        index=pd.to_datetime(d["time"]).date)


def owm_forecast(lat, lon):
    key = os.environ.get("OPENWEATHER_API_KEY")
    env = HERE / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("OPENWEATHER_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        return None
    r = requests.get("https://api.openweathermap.org/data/2.5/forecast",
                     params={"lat": lat, "lon": lon, "appid": key, "units": "metric"},
                     timeout=30)
    if r.status_code != 200:
        print(f"OpenWeatherMap error {r.status_code}: {r.json().get('message')}")
        return None
    tz = r.json()["city"]["timezone"]
    rows = [(pd.to_datetime(i["dt"] + tz, unit="s").date(),
             i["main"]["temp_max"], i["main"]["temp_min"]) for i in r.json()["list"]]
    d = pd.DataFrame(rows, columns=["date", "tmax", "tmin"])
    return d.groupby("date").agg(owm_max=("tmax", "max"), owm_min=("tmin", "min"))


def run_city(city, verbose=True):
    """Train, test and forecast one city. Returns (metrics, forecast, last_day)."""
    lat, lon = CITIES[city]
    df = load_history(city, lat, lon)
    if verbose:
        print(f"{city.title()}: {len(df)} days of data, {df.index[0].date()} to {df.index[-1].date()}")
    X = make_features(df)
    split = pd.Timestamp("2024-01-01")
    last_X = X.iloc[[-1]]
    last_day = df.index[-1]
    metrics, preds = [], {}
    for h in range(1, HORIZON + 1):
        for tgt in ["tmax", "tmin"]:
            y = df[tgt].shift(-h)
            ok = X.notna().all(axis=1) & y.notna()
            tr, te = ok & (X.index < split), ok & (X.index >= split)
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05)
            m.fit(X[tr], y[tr])
            mae = mean_absolute_error(y[te], m.predict(X[te]))
            naive = mean_absolute_error(y[te], df.loc[te, tgt])  # "same as today"
            metrics.append({"days_ahead": h, "target": tgt,
                            "model_mae": round(mae, 2), "naive_mae": round(naive, 2)})
            m.fit(X[ok], y[ok])                                 # refit on all data
            preds.setdefault(last_day + timedelta(days=h), {})[tgt] = m.predict(last_X)[0]
    out = pd.DataFrame(preds).T.round(1)
    out.index = out.index.date
    out.columns = ["model_max", "model_min"]
    om = openmeteo_forecast(lat, lon)
    if om is not None:
        out = out.join(om, how="outer")
    owm = owm_forecast(lat, lon)
    if owm is not None:
        out = out.join(owm.round(1), how="outer")
    elif verbose:
        print("\n(OpenWeatherMap comparison skipped: no key set, or key not active yet)")
    return metrics, out, last_day


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    city = (sys.argv[1] if len(sys.argv) > 1 else "bhairahawa").lower()
    if city not in CITIES:
        sys.exit(f"Unknown city. Choose from: {', '.join(CITIES)}")
    metrics, out, last_day = run_city(city)
    print("\nTest on 2024-01-01 onward (days the model never saw)")
    print(f"{'day':>5} {'target':>6} {'model MAE':>10} {'naive MAE':>10}")
    for r in metrics:
        print(f"{'+' + str(r['days_ahead']):>5} {r['target']:>6} {r['model_mae']:>9.2f}° {r['naive_mae']:>9.2f}°")
    print(f"\nForecast (°C), starting from last available data on {last_day.date()}:")
    print(out.to_string())
    out.to_csv(HERE / f"forecast_{city}.csv")


if __name__ == "__main__":
    main()
