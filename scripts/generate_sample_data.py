"""Generate a deterministic synthetic equipment-failure dataset."""
from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    machine_type = rng.choice(["A", "B", "C"], size=n_rows, p=[0.45, 0.35, 0.20])
    shift = rng.choice(["day", "evening", "night"], size=n_rows)
    ambient = np.clip(rng.normal(25, 6, n_rows), 8, 43)
    temperature = np.clip(ambient + rng.normal(42, 9, n_rows), 35, 105)
    vibration = np.clip(rng.lognormal(mean=1.15, sigma=0.42, size=n_rows), 0.7, 12)
    pressure = np.clip(rng.normal(6.2, 1.1, n_rows), 2.5, 10.5)
    power = np.clip(rng.normal(18, 4.5, n_rows), 6, 34)
    runtime = rng.integers(100, 9000, n_rows)
    maintenance_age = rng.integers(1, 240, n_rows)
    machine_effect = np.select(
        [machine_type == "A", machine_type == "B", machine_type == "C"],
        [0.0, 0.35, 0.65],
        default=0.0,
    )
    shift_effect = np.select(
        [shift == "day", shift == "evening", shift == "night"],
        [0.0, 0.12, 0.22],
        default=0.0,
    )

    # Synthetic risk mechanism: designed for a teaching demonstration only.
    linear_risk = (
        -4.35
        + 0.045 * (temperature - 65)
        + 0.62 * (vibration - 3.5)
        - 0.18 * (pressure - 6.0)
        + 0.00022 * (runtime - 3000)
        + 0.006 * (maintenance_age - 90)
        + 0.035 * (power - 18)
        + machine_effect
        + shift_effect
    )
    probability = 1 / (1 + np.exp(-linear_risk))
    failure = rng.binomial(1, probability)

    frame = pd.DataFrame({
        "machine_type": machine_type,
        "shift": shift,
        "ambient_temperature_c": ambient.round(2),
        "machine_temperature_c": temperature.round(2),
        "vibration_mm_s": vibration.round(3),
        "pressure_bar": pressure.round(2),
        "power_consumption_kw": power.round(2),
        "runtime_hours": runtime,
        "days_since_maintenance": maintenance_age,
        "failure_within_7d": failure,
    })

    # Add a small amount of missing feature data to demonstrate imputation.
    for column in ["pressure_bar", "power_consumption_kw"]:
        missing_idx = rng.choice(frame.index, size=max(1, n_rows // 100), replace=False)
        frame.loc[missing_idx, column] = np.nan
    return frame


def generate_solar_dataset(n_rows: int = 1200, seed: int = 123) -> pd.DataFrame:
    """Generate synthetic solar-generation observations for regression demos."""
    rng = np.random.default_rng(seed)
    irradiance = np.clip(rng.normal(620, 230, n_rows), 60, 1150)
    ambient = np.clip(rng.normal(24, 8, n_rows), 2, 44)
    cloud = np.clip(rng.beta(1.8, 2.8, n_rows) * 100, 0, 100)
    wind = np.clip(rng.gamma(2.2, 2.0, n_rows), 0, 16)
    tilt = rng.uniform(5, 45, n_rows)
    age = rng.uniform(0, 22, n_rows)
    capacity = rng.choice([5, 10, 20, 50, 100], size=n_rows, p=[.15, .25, .25, .2, .15])
    region = rng.choice(["coastal", "inland", "dry", "temperate"], size=n_rows)
    module_temp = ambient + irradiance * 0.026 - wind * 0.35 + rng.normal(0, 2.2, n_rows)
    orientation_factor = 0.94 + 0.06 * np.cos(np.deg2rad(tilt - 25))
    temperature_factor = np.clip(1 - 0.004 * (module_temp - 25), 0.72, 1.08)
    cloud_factor = 1 - 0.0018 * cloud
    degradation_factor = 1 - 0.006 * age
    region_effect = np.select(
        [region == "coastal", region == "inland", region == "dry", region == "temperate"],
        [0.99, 1.00, 1.03, 0.97], default=1.0
    )
    output_kw = (
        capacity * (irradiance / 1000) * orientation_factor * temperature_factor
        * cloud_factor * degradation_factor * region_effect
        + rng.normal(0, np.maximum(capacity * 0.018, 0.08), n_rows)
    )
    output_kw = np.clip(output_kw, 0, None)
    return pd.DataFrame({
        "irradiance_w_m2": irradiance.round(2),
        "ambient_temperature_c": ambient.round(2),
        "module_temperature_c": module_temp.round(2),
        "cloud_cover_pct": cloud.round(2),
        "wind_speed_m_s": wind.round(2),
        "panel_tilt_deg": tilt.round(2),
        "panel_age_years": age.round(2),
        "system_capacity_kw": capacity,
        "region": region,
        "solar_output_kw": output_kw.round(3),
    })


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    equipment_path = data_dir / "sample_equipment_failure.csv"
    solar_path = data_dir / "sample_solar_output.csv"
    generate_dataset().to_csv(equipment_path, index=False)
    generate_solar_dataset().to_csv(solar_path, index=False)
    print(f"Generated {equipment_path}")
    print(f"Generated {solar_path}")
