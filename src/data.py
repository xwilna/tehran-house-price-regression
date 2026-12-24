"""Data layer: documented SYNTHETIC Tehran housing data + real-CSV loader.

IMPORTANT: the bundled generator produces *synthetic* listings modeled on
the structure of Tehran's housing market (district tiers, area, rooms,
building age, amenities). Prices are illustrative magnitudes in million
Toman, NOT real market data, and must never be quoted as such. Use
``load_csv`` with a real dataset to run the same pipeline on real listings.

Generation process (seeded, fully reproducible):
  1. Pick a district from 12 named districts grouped in 4 tiers
     (north / north-central / central / south), each tier with a base
     price-per-m2 (million Toman) and a sampling weight.
  2. Sample area (log-normal, clipped 35-450 m2; larger in higher tiers),
     rooms (correlated with area), building age (0-40 y), floor,
     elevator/parking/storage (probabilities rise with tier and newness).
  3. price_per_m2 = tier_base * district_factor
                     * age_discount (newer = pricier, up to -35% at 40 y)
                     * amenity_premiums (elevator +6%, parking +5%, storage +2%)
                     * floor_premium (mid/high floors slightly pricier
                       when an elevator exists, cheaper without)
                     * log-normal noise (sigma=0.18)
  4. total_price = price_per_m2 * area, rounded.
"""
import numpy as np
import pandas as pd

# district -> (tier, district price factor relative to tier base)
DISTRICTS = {
    "Tajrish": ("north", 1.25), "Saadat Abad": ("north", 1.10),
    "Vanak": ("north", 1.05), "Pasdaran": ("north", 1.00),
    "Yousef Abad": ("north_central", 1.05), "Sattarkhan": ("north_central", 0.95),
    "Amir Abad": ("north_central", 0.90), "Punak": ("north_central", 0.85),
    "Enghelab": ("central", 1.00), "Narmak": ("central", 0.90),
    "Tehranpars": ("central", 0.85), "Shahr-e Rey": ("south", 0.90),
    "Nazi Abad": ("south", 1.00), "Javadiyeh": ("south", 0.85),
}
# Illustrative base price per m2 (million Toman) and sampling weight per tier.
TIERS = {
    "north":         {"base_ppm2": 180.0, "weight": 0.28, "area_mu": 4.85},
    "north_central": {"base_ppm2": 110.0, "weight": 0.32, "area_mu": 4.70},
    "central":       {"base_ppm2": 75.0,  "weight": 0.25, "area_mu": 4.60},
    "south":         {"base_ppm2": 45.0,  "weight": 0.15, "area_mu": 4.55},
}

REQUIRED_COLUMNS = ["district", "area_m2", "rooms", "building_age_years",
                    "floor", "elevator", "parking", "storage", "price_million_toman"]


def generate_synthetic(n=4000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(DISTRICTS)
    tier_of = [DISTRICTS[d][0] for d in names]
    weights = np.array([TIERS[t]["weight"] / tier_of.count(t) for t in tier_of])
    weights /= weights.sum()
    district = rng.choice(names, size=n, p=weights)
    tier = np.array([DISTRICTS[d][0] for d in district])
    district_factor = np.array([DISTRICTS[d][1] for d in district])
    base_ppm2 = np.array([TIERS[t]["base_ppm2"] for t in tier])
    area_mu = np.array([TIERS[t]["area_mu"] for t in tier])

    area = np.clip(rng.lognormal(area_mu, 0.42), 35, 450).round()
    rooms = np.clip(np.round(area / 45 + rng.normal(0, 0.6, n)), 1, 6).astype(int)
    age = np.clip(rng.gamma(shape=2.0, scale=6.0, size=n), 0, 40).round().astype(int)
    floor = rng.integers(0, 12, n)
    tier_rank = np.array([["south", "central", "north_central", "north"].index(t)
                          for t in tier])
    p_elevator = np.clip(0.25 + 0.18 * tier_rank + 0.10 * (age < 10)
                         + 0.05 * (floor > 4), 0, 0.97)
    elevator = (rng.random(n) < p_elevator).astype(int)
    parking = (rng.random(n) < np.clip(0.30 + 0.15 * tier_rank, 0, 0.95)).astype(int)
    storage = (rng.random(n) < np.clip(0.35 + 0.12 * tier_rank, 0, 0.95)).astype(int)

    age_factor = 1 - 0.35 * (1 - np.exp(-age / 15.0))
    amenity = 1 + 0.06 * elevator + 0.05 * parking + 0.02 * storage
    floor_factor = np.where(elevator == 1,
                            1 + 0.004 * np.minimum(floor, 8),
                            1 - 0.015 * np.maximum(floor - 2, 0))
    noise = rng.lognormal(mean=0.0, sigma=0.18, size=n)
    ppm2 = base_ppm2 * district_factor * age_factor * amenity * floor_factor * noise
    price = (ppm2 * area).round()

    return pd.DataFrame({
        "district": district, "tier": tier, "area_m2": area, "rooms": rooms,
        "building_age_years": age, "floor": floor, "elevator": elevator,
        "parking": parking, "storage": storage,
        "price_per_m2_million_toman": ppm2.round(1),
        "price_million_toman": price,
    })


def load_csv(path) -> pd.DataFrame:
    """Load a real listings CSV and validate the expected schema.

    Required columns: see REQUIRED_COLUMNS. ``tier`` is derived from the
    district name when known, otherwise set to "unknown".
    """
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}. "
                         f"Expected: {REQUIRED_COLUMNS}")
    df = df.copy()
    if "tier" not in df.columns:
        df["tier"] = df["district"].map(
            lambda d: DISTRICTS.get(d, ("unknown", 1.0))[0])
    return df
