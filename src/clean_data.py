import re
import pandas as pd

RAW_DATA_PATH = "../data/cars.csv"
CLEANED_DATA_PATH = "../data/cars_cleaned.csv"

MISSING_LIKE_VALUES = {
    "",
    " ",
    "nan",
    "NaN",
    "NAN",
    "null",
    "Null",
    "NULL",
    "none",
    "None",
    "NONE",
}

# Standardize column names to snake_case
def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    new_columns = []

    for col in df.columns:
        clean_col = col.strip().lower()

        clean_col = clean_col.replace("(", "_")
        clean_col = clean_col.replace(")", "")
        clean_col = clean_col.replace("-", "_")
        clean_col = clean_col.replace("/", "_")

        clean_col = re.sub(r"\s+", "_", clean_col)
        clean_col = re.sub(r"[^a-z0-9_]", "", clean_col)
        clean_col = re.sub(r"_+", "_", clean_col)
        clean_col = clean_col.strip("_")

        new_columns.append(clean_col)

    df.columns = new_columns

  
    return df


# Remove leading and trailing spaces from all text columns
def _strip_string_values(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    text_columns = df.select_dtypes(include=["str"]).columns

    for col in text_columns:
        df[col] = df[col].astype(str).str.strip()

    return df


# Replace missing-like string values with real NaN values
def _replace_missing_like_values(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df = df.replace(list(MISSING_LIKE_VALUES), pd.NA)

    return df



# Convert expected numeric columns to numeric types
def _convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    numeric_columns = [
        'priceUSD', 'year', 'mileage(kilometers)', 'volume(cm3)'
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# Clean and standardize categorical text values
def _clean_categorical_values(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    categorical_columns = [
        'make', 'model', 'condition', 'fuel_type', 
           'color', 'transmission', 'drive_unit', 'segment'
    ]

    for col in categorical_columns:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("string")
                .str.strip()
                .str.lower()
            )


   

    return df

# Remove rows where the target value is missing.
def _remove_rows_with_missing_target(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df = df.dropna(subset=["priceUSD"])

    return df

# Remove rows where values are missing.
def _remove_rows_with_missing_values(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df = df.dropna()
    

    return df

# Run the full data cleaning pipeline.
def clean(df: pd.DataFrame) -> pd.DataFrame:

    df_clean = (
        df
        .pipe(_standardize_column_names)
        .pipe(_strip_string_values)
        .pipe(_replace_missing_like_values)
        .pipe(_convert_numeric_columns)
        .pipe(_clean_categorical_values)
       # .pipe(_remove_rows_with_missing_target)
        .pipe(_remove_rows_with_missing_values)
        .reset_index(drop=True)
    )

    return df_clean




def main() -> None:
    """Load raw data, clean it, and save the cleaned dataset."""
    print("Loading raw dataset...")

    df_raw = pd.read_csv(RAW_DATA_PATH)

    print("Cleaning dataset...")

    df_cleaned = clean(df_raw)
   

    print("Saving cleaned dataset...")

    df_cleaned.to_csv(CLEANED_DATA_PATH, index=False)

    print(f"Cleaned dataset saved to: {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    main()
