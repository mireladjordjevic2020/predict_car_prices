import numpy as np
import pandas as pd


# Add car_age feature and remove invalid manufacturing years.
def _add_car_age_feature(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    current_year = pd.Timestamp.now().year

    # Remove missing and invalid manufacturing years
    df = df[
        df["year"].notna()
        & (df["year"] > 0)
        & (df["year"] <= current_year)
    ].copy()

    # Calculate car age
    df["car_age"] = current_year - df["year"]

    # Keep cars manufactured within the last 30 years
    df = df[
        (df["car_age"] > 0)
        & (df["car_age"] <= 30)
    ].copy()

    return df
# Create vehicle age category
def _add_vehicle_age_category(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    bins = [-1, 3, 7, 15, 30]
    labels = [
        'Recent',
        'Relatively new',
        'Mid-age',
        'Old'
    ]

    df['vehicle_age_category'] = pd.cut(
        df['car_age'],
        bins=bins,
        labels=labels
    )

    return df

# Adjust extreme priceUSD values by removing outliers based on the interquartile range (IQR).
def _remove_price_outliers(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    Q1 = df["priceusd"].quantile(0.25)
    Q3 = df["priceusd"].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df = df[
        (df["priceusd"] >= lower_limit)
        & (df["priceusd"] <= upper_limit)
    ].copy()

    return df   

# mileage_per_year 
def _add_mileage_per_year_feature(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["mileage_per_year"] = df["mileage_kilometers"] / df["car_age"]

    return df

# engine_volume_liters
def _add_engine_volume_liters_feature(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["engine_volume_liters"] = df["volume_cm3"] / 1000

    return df

# is_newer_car
def _add_is_newer_car_feature(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["is_newer_car"] = (df["car_age"] <= 5).astype(int)

    return df

# is_high_mileage
def _add_is_high_mileage_feature(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["is_high_mileage"] = (df["mileage_kilometers"] > 150000).astype(int)

    return df


def _remove_mileage_outliers(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    Q1 = df["mileage_kilometers"].quantile(0.25)
    Q3 = df["mileage_kilometers"].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = max(0, Q1 - 1.5 * IQR)
    upper_limit = Q3 + 1.5 * IQR

    df = df[
        (df["mileage_kilometers"] >= lower_limit)
        & (df["mileage_kilometers"] <= upper_limit)
    ].copy()

    return df


# Run the full feature engineering pipeline.
def build_features(df: pd.DataFrame) -> pd.DataFrame:

    df_features = (
        df
        .pipe(_add_car_age_feature)
        .pipe(_remove_price_outliers)
        .pipe(_add_mileage_per_year_feature)
        .pipe(_add_engine_volume_liters_feature)
        .pipe( _add_is_newer_car_feature)
        .pipe(_add_is_high_mileage_feature)
        .pipe(_add_vehicle_age_category)
        .reset_index(drop=True)
    )

    return df_features




CLEANED_DATA_PATH = "../data/cars_cleaned.csv"
FEATURES_DATA_PATH = "../data/cars_cleaned_with_features.csv"


def main() -> None:
    """Load cleaned data, build features, and save the feature-engineered dataset."""
    print("Loading cleaned dataset...")

    df_cleaned = pd.read_csv(CLEANED_DATA_PATH)

    print("Building features...")

    df_features = build_features(df_cleaned)

    print("Saving feature-engineered dataset...")

    df_features.to_csv(FEATURES_DATA_PATH, index=False)

    print(f"Feature-engineered dataset saved to: {FEATURES_DATA_PATH}")


if __name__ == "__main__":
    main()