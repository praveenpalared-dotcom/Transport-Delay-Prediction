"""
Synthetic Transit Data Generator
Generates realistic GTFS-like transit delay data and weather data for modeling.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
np.random.seed(SEED)

# Configuration
NUM_DAYS = 30
INTERVAL_MINUTES = 5
ROUTES = ["R1", "R2", "R3", "R4", "R5"]
STOPS_PER_ROUTE = 10
VEHICLES_PER_ROUTE = 3

# Route-specific delay biases (seconds)
ROUTE_BIAS = {"R1": 0, "R2": 30, "R3": -10, "R4": 50, "R5": 20}

# Weather condition transition probabilities (Markov chain)
WEATHER_TRANSITIONS = {
    "Clear": {"Clear": 0.85, "Rain": 0.08, "Fog": 0.05, "Snow": 0.02},
    "Rain": {"Clear": 0.30, "Rain": 0.55, "Fog": 0.10, "Snow": 0.05},
    "Fog": {"Clear": 0.40, "Rain": 0.10, "Fog": 0.45, "Snow": 0.05},
    "Snow": {"Clear": 0.20, "Rain": 0.10, "Fog": 0.05, "Snow": 0.65},
}

WEATHER_DELAY_IMPACT = {"Clear": 0, "Rain": 60, "Snow": 120, "Fog": 40}


def gaussian_peak(hour, center, sigma):
    """Gaussian function to model rush-hour delay peaks."""
    return np.exp(-0.5 * ((hour - center) / sigma) ** 2)


def generate_weather_data(start_date, num_days):
    """Generate synthetic hourly weather data with Markov transitions."""
    hours = num_days * 24
    timestamps = pd.date_range(start=start_date, periods=hours, freq="h")

    conditions = []
    current = "Clear"
    for _ in range(hours):
        conditions.append(current)
        probs = WEATHER_TRANSITIONS[current]
        states = list(probs.keys())
        current = np.random.choice(states, p=[probs[s] for s in states])

    # Temperature: seasonal daily cycle (cooler at night, warmer midday)
    hour_of_day = timestamps.hour
    base_temp = 15  # baseline celsius
    temp = base_temp + 8 * np.sin((hour_of_day.values - 6) * np.pi / 12)
    temp = temp + np.random.normal(0, 2, size=hours)

    # Adjust temp for weather
    for i, cond in enumerate(conditions):
        if cond == "Snow":
            temp[i] -= 10
        elif cond == "Rain":
            temp[i] -= 3

    precipitation = np.zeros(hours)
    for i, cond in enumerate(conditions):
        if cond == "Rain":
            precipitation[i] = np.random.exponential(2.0)
        elif cond == "Snow":
            precipitation[i] = np.random.exponential(1.5)

    wind_speed = np.abs(np.random.normal(15, 8, size=hours))

    weather_df = pd.DataFrame({
        "Timestamp": timestamps,
        "Temperature_C": np.round(temp, 1),
        "Precipitation_mm": np.round(precipitation, 1),
        "Weather_Condition": conditions,
        "Wind_Speed_kmh": np.round(wind_speed, 1),
    })

    return weather_df


def generate_transit_data(start_date, num_days, weather_df):
    """Generate synthetic transit delay data with realistic patterns."""
    intervals_per_day = (24 * 60) // INTERVAL_MINUTES
    total_intervals = num_days * intervals_per_day
    timestamps = pd.date_range(
        start=start_date, periods=total_intervals, freq=f"{INTERVAL_MINUTES}min"
    )

    # Pre-compute weather lookup (hourly -> 5-min by forward fill)
    weather_lookup = weather_df.set_index("Timestamp")["Weather_Condition"]
    weather_lookup = weather_lookup.reindex(timestamps, method="ffill")

    records = []
    for route in ROUTES:
        stops = [f"S{route}_{i+1}" for i in range(STOPS_PER_ROUTE)]
        vehicles = [f"V{route}_{j+1}" for j in range(VEHICLES_PER_ROUTE)]

        for stop_idx, stop in enumerate(stops):
            # Track previous delays for autocorrelation per vehicle
            prev_delay = {v: 0.0 for v in vehicles}

            for t_idx, ts in enumerate(timestamps):
                # Assign a vehicle (rotate)
                vehicle = vehicles[t_idx % len(vehicles)]

                hour = ts.hour + ts.minute / 60.0
                day_of_week = ts.dayofweek

                # 1. Rush hour effect
                morning_rush = gaussian_peak(hour, center=8.0, sigma=1.5) * 120
                evening_rush = gaussian_peak(hour, center=17.5, sigma=1.5) * 150
                rush_effect = morning_rush + evening_rush

                # 2. Weekday factor
                weekday_factor = 1.0 if day_of_week < 5 else 0.4

                # 3. Route bias
                route_effect = ROUTE_BIAS[route]

                # 4. Stop position effect (delays accumulate along route)
                stop_factor = 1.0 + stop_idx * 0.1

                # 5. Weather effect
                weather_cond = weather_lookup.iloc[t_idx]
                weather_effect = WEATHER_DELAY_IMPACT.get(weather_cond, 0)

                # 6. Autocorrelation (capped to prevent runaway growth)
                autocorr = 0.3 * min(prev_delay[vehicle], 600)

                # 7. Random noise
                noise = np.random.normal(0, 20)

                # 8. Base delay
                base = 30

                delay = (
                    base
                    + rush_effect * weekday_factor
                    + route_effect
                    + weather_effect * weekday_factor
                    + noise
                ) * stop_factor + autocorr

                delay = max(0, min(delay, 900))  # Cap at 15 minutes
                prev_delay[vehicle] = delay

                records.append({
                    "Timestamp": ts,
                    "RouteID": route,
                    "StopID": stop,
                    "VehicleID": vehicle,
                    "Delay_Seconds": round(delay, 1),
                })

    df = pd.DataFrame(records)
    df = df.sort_values(["Timestamp", "RouteID", "StopID"]).reset_index(drop=True)
    return df


def main():
    """Generate and save synthetic datasets."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    start_date = "2025-03-01"
    print("Generating weather data...")
    weather_df = generate_weather_data(start_date, NUM_DAYS)
    weather_path = os.path.join(data_dir, "weather_synthetic.csv")
    weather_df.to_csv(weather_path, index=False)
    print(f"  Saved {len(weather_df)} weather records to {weather_path}")

    print("Generating transit data (this may take a moment)...")
    transit_df = generate_transit_data(start_date, NUM_DAYS, weather_df)
    transit_path = os.path.join(data_dir, "synthetic_transit.csv")
    transit_df.to_csv(transit_path, index=False)
    print(f"  Saved {len(transit_df)} transit records to {transit_path}")

    # Quick summary
    print("\n--- Data Summary ---")
    print(f"Date range: {transit_df['Timestamp'].min()} to {transit_df['Timestamp'].max()}")
    print(f"Routes: {transit_df['RouteID'].nunique()}")
    print(f"Stops: {transit_df['StopID'].nunique()}")
    print(f"Avg delay: {transit_df['Delay_Seconds'].mean():.1f}s")
    print(f"Max delay: {transit_df['Delay_Seconds'].max():.1f}s")


if __name__ == "__main__":
    main()
