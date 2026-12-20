"""Run every city and write dashboard JSON files (rows + the code that made them)."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from predict import CITIES, run_city

HERE = Path(__file__).parent
OUT = HERE / "dashboard_data"
OUT.mkdir(exist_ok=True)


def num(v):
    return None if pd.isna(v) else float(v)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    forecast, accuracy = [], []
    for city in CITIES:
        print("Running", city)
        metrics, out, last_day = run_city(city, verbose=False)
        for d, r in out.iterrows():
            forecast.append({"city": city.title(), "date": str(d),
                             **{c: num(r.get(c)) for c in
                                ["model_max", "model_min", "openmeteo_max", "openmeteo_min",
                                 "owm_max", "owm_min"]},
                             "history_until": str(last_day.date()),
                             "lat": CITIES[city][0], "lon": CITIES[city][1]})
        for m in metrics:
            accuracy.append({"city": city.title(), **m})
    code = [{"label": "predict.py", "value": (HERE / "predict.py").read_text(encoding="utf-8"),
             "type": "code", "lang": "python"},
            {"label": "export_dashboard.py", "value": Path(__file__).read_text(encoding="utf-8"),
             "type": "code", "lang": "python"},
            {"label": "Made", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    (OUT / "forecast.json").write_text(json.dumps({"rows": forecast, "meta": code}), encoding="utf-8")
    (OUT / "accuracy.json").write_text(json.dumps({"rows": accuracy, "meta": code}), encoding="utf-8")
    page = (HERE / "dashboard_template.html").read_text(encoding="utf-8")
    data = json.dumps({"forecast": forecast, "accuracy": accuracy,
                       "cities": {c.title(): ll for c, ll in CITIES.items()},
                       "made": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    v = HERE / "vendor"
    prov = (v / "nepal_provinces.min.json").read_text(encoding="utf-8")
    data = data[:-1] + ', "provinces": ' + prov + "}"
    page = (page.replace("/*__LEAFLET_CSS__*/", (v / "leaflet.css").read_text(encoding="utf-8"))
                .replace("/*__LEAFLET_JS__*/", (v / "leaflet.js").read_text(encoding="utf-8").replace("</script", "<\\/script"))
                .replace("__DATA__", data.replace("</", "<\\/")))
    (HERE / "dashboard.html").write_text(page, encoding="utf-8")
    (HERE / "index.html").write_text(page, encoding="utf-8")   # served by GitHub Pages
    print(len(forecast), "forecast rows,", len(accuracy), "accuracy rows")
    print("Open", HERE / "dashboard.html")


if __name__ == "__main__":
    main()
