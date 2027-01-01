"""Extract Phase 4b causal ERA5 steering & shear for 2008-2020 (strictly <= 2020; Sealed Test untouched)."""
from hurricast.data.era5_steering import extract_era5_steering_for_samples
from hurricast.models.features import load_dev_samples


def main():
    # ATCF TVCN operational consensus begins in 2008; extract 2008-2020 with 12 parallel workers
    df_dev = load_dev_samples(min_year=2008, max_year=2020, allow_sealed_test=False)
    print(f"Extracting causal ERA5 steering & 200-850 hPa shear for {len(df_dev)} cycles (2008-2020)...", flush=True)
    df_era5 = extract_era5_steering_for_samples(
        df_dev,
        out_path="/workspace/hurricast/processed/era5_steering_2008_2020.parquet",
        allow_sealed_test=False,
        batch_size=24,
        max_workers=12,
    )
    print("ERA5 steering summary:", df_era5[["era5_spd500", "era5_shear_mag", "era5_deep_spd"]].describe().round(2).to_dict(), flush=True)


if __name__ == "__main__":
    main()
