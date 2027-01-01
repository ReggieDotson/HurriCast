"""Extract Phase 4b causal datasets (strictly 2001-2020; Sealed Test 2021-2025 untouched)."""
from hurricast.data.atcf_extended import parse_atcf_extended_and_gefs
from hurricast.data.era5_steering import extract_era5_steering_for_samples
from hurricast.models.features import load_dev_samples


def main():
    print("=== Step 1: Parse Extended ATCF Dynamical Models & GEFS Spread (2001-2020) ===", flush=True)
    df_models, df_gefs = parse_atcf_extended_and_gefs(years=range(2001, 2021), allow_sealed_test=False)
    print("Extended ATCF techs:", df_models["tech"].value_counts().to_dict(), flush=True)
    print("GEFS spread years:", sorted(df_gefs["year"].unique().tolist()), flush=True)

    print("=== Step 2: Extract Causal ARCO-ERA5 Steering & 200-850 hPa Shear (2001-2020) ===", flush=True)
    df_dev = load_dev_samples(min_year=2001, max_year=2020, allow_sealed_test=False)
    df_era5 = extract_era5_steering_for_samples(df_dev, allow_sealed_test=False)
    print("ERA5 steering summary:", df_era5[["era5_spd500", "era5_shear_mag", "era5_deep_spd"]].describe().round(2).to_dict(), flush=True)


if __name__ == "__main__":
    main()
