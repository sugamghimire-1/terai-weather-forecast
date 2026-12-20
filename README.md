# Terai Temperature Forecast 🌡️🇳🇵

A machine-learning temperature forecast for seven cities in Nepal's Terai plains, with an interactive dashboard that compares it against two professional forecasts.

**Live dashboard:** https://sugamghimire-1.github.io/terai-weather-forecast/

## What it does

- **Predicts daily high and low temperatures 1–5 days ahead** for Bhairahawa, Nepalgunj, Dhangadhi, Biratnagar, Janakpur, Birgunj and Bharatpur.
- **Learns from 26 years of daily weather** (2000 to today) downloaded free from [NASA POWER](https://power.larc.nasa.gov/).
- **Compares itself with real forecasts** from [Open-Meteo](https://open-meteo.com/) and [OpenWeatherMap](https://openweathermap.org/).
- **Live location.** Press 📡 Live location to see yourself as a moving blue dot. The weather panel refreshes every time you move 500 m, so the forecast follows you on a trip.
- **Interactive map of Nepal.** Search any town, switch between street and satellite views, click any spot (even your own house) and get its hourly forecast for the next 7 days, with a time slider.

## How accurate is it?

The model was trained on 2000–2023 and tested on 2024–2026, days it had never seen. Here is the average error for Bhairahawa:

| Days ahead | High temp error | Low temp error | "Same as today" guess (high / low) |
|---|---|---|---|
| +1 | 1.1 °C | 0.8 °C | 1.1 / 0.9 °C |
| +3 | 1.5 °C | 1.2 °C | 1.7 / 1.4 °C |
| +5 | 1.6 °C | 1.3 °C | 2.0 / 1.6 °C |

The model beats the simple "tomorrow will be like today" guess at every step, and the gap widens further ahead. It does not beat professional forecasts, which use satellites and full atmospheric physics. It shows how far a single-station machine-learning model can go.

## How it works

1. `predict.py` downloads daily max/min temperature, rainfall and humidity for each city from NASA POWER.
2. For each of the next 5 days it trains a gradient-boosting model (`scikit-learn` `HistGradientBoostingRegressor`). The model's inputs are the past 7 days of weather plus the time of year.
3. It fetches the Open-Meteo forecast and, if you have a key, the OpenWeatherMap 5-day forecast for comparison.
4. `export_dashboard.py` runs every city and builds `index.html`, a single self-contained page with the data, map library and Nepal province borders built in.

## Run it yourself

Requires Python 3.10+.

```bash
git clone https://github.com/sugamghimire-1/terai-weather-forecast.git
cd terai-weather-forecast
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Optional: OpenWeatherMap comparison.** Get a free key at https://home.openweathermap.org/api_keys, copy `.env.example` to `.env`, and put your key in it. Never commit `.env`.

**Forecast one city in the terminal:**

```bash
python predict.py bhairahawa
```

**Rebuild the dashboard with fresh forecasts:**

```bash
python export_dashboard.py
```

Then open `index.html` in your browser, or commit and push it to update the live site.

## Project files

| File | Purpose |
|---|---|
| `predict.py` | Downloads history, trains, tests and forecasts one city |
| `export_dashboard.py` | Runs all cities and builds the dashboard |
| `dashboard_template.html` | Dashboard design and code (data is filled in by the export) |
| `index.html` | The built dashboard served by GitHub Pages |
| `vendor/` | Leaflet map library and Nepal province borders, bundled so the map works offline |

## Data sources and credits

- Historical weather: [NASA POWER](https://power.larc.nasa.gov/)
- Forecasts: [Open-Meteo](https://open-meteo.com/) (free, no key) and [OpenWeatherMap](https://openweathermap.org/)
- Province borders: [geoBoundaries](https://www.geoboundaries.org/) (CC BY 4.0)
- Map: [Leaflet](https://leafletjs.com/), © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, satellite imagery © Esri
- Place search: Open-Meteo Geocoding; addresses: OpenStreetMap Nominatim

## Note

The forecasts on the live site are a snapshot from the last time `export_dashboard.py` was run and pushed. The map, place search and click-for-weather features fetch live data in your browser.
