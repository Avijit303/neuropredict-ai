# Sample Data Dictionary

Both included CSV files are synthetic and are generated locally by `scripts/generate_sample_data.py`. They are intended for software demonstration and repeatable tests, not scientific claims about real machines or solar installations.

## Equipment failure classification dataset

File: `data/sample_equipment_failure.csv`

| Column | Meaning | Type |
|---|---|---|
| `machine_type` | Synthetic machine category (A, B, or C) | Categorical |
| `shift` | Synthetic operating shift | Categorical |
| `ambient_temperature_c` | Ambient temperature in Celsius | Numeric |
| `machine_temperature_c` | Machine temperature in Celsius | Numeric |
| `vibration_mm_s` | Vibration measurement in mm/s | Numeric |
| `pressure_bar` | Operating pressure in bar | Numeric |
| `power_consumption_kw` | Power consumption in kW | Numeric |
| `runtime_hours` | Accumulated runtime hours | Numeric |
| `days_since_maintenance` | Days since last maintenance | Numeric |
| `failure_within_7d` | Synthetic binary outcome (0 or 1) | Target |

A small proportion of feature values are deliberately missing to demonstrate pipeline imputation. The target is generated from a designed probabilistic relationship and must not be interpreted as a real-world failure-risk model.

## Solar output regression dataset

File: `data/sample_solar_output.csv`

| Column | Meaning | Type |
|---|---|---|
| `irradiance_w_m2` | Synthetic plane-of-array irradiance in W/m² | Numeric |
| `ambient_temperature_c` | Ambient temperature in Celsius | Numeric |
| `module_temperature_c` | Estimated module temperature in Celsius | Numeric |
| `cloud_cover_pct` | Synthetic cloud-cover percentage | Numeric |
| `wind_speed_m_s` | Wind speed in m/s | Numeric |
| `panel_tilt_deg` | Panel tilt angle in degrees | Numeric |
| `panel_age_years` | Synthetic panel age in years | Numeric |
| `system_capacity_kw` | System capacity in kW | Numeric |
| `region` | Synthetic region category | Categorical |
| `solar_output_kw` | Synthetic output in kW | Target |

The solar target is produced from a simplified, deliberately constructed formula with random noise. It is useful for testing regression code paths, but it is not a validated photovoltaic performance model.
