"""Generate realistic synthetic D0 SKU-weekly dataset for instant TabM local testing."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate_sample(output_path: Path, n_skus: int = 25, n_weeks: int = 110, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-07-03", periods=n_weeks, freq="W-MON")
    categories = ["Smartphones", "Laptops", "Audio", "Accessories"]
    brands = ["TechOne", "Nova", "Pulse", "Apex", "Zenith"]

    rows = []
    for i in range(1, n_skus + 1):
        sku = f"SKU_{i:04d}"
        cat = categories[i % len(categories)]
        brand = brands[i % len(brands)]
        base = rng.uniform(5.0, 25.0)
        amp = rng.uniform(1.5, 6.0)
        phase = rng.uniform(0, 2 * np.pi)

        for t, w in enumerate(weeks):
            season = amp * np.sin(2.0 * np.pi * t / 52.0 + phase)
            promo = 1 if rng.random() < 0.15 else 0
            mean_q = max(0.2, base + season + 4.0 * promo)
            qty = float(rng.poisson(mean_q))
            if rng.random() < 0.008:
                qty = np.nan
            rows.append({
                "SKU_ID": sku,
                "week_start": w.strftime("%Y-%m-%d"),
                "Quantity": qty,
                "CategoryName": cat,
                "BrandName": brand,
                "promo_flag": promo,
            })

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


if __name__ == "__main__":
    generate_sample(Path(__file__).resolve().parent / "es_sales_wk_D0_sample.csv")
