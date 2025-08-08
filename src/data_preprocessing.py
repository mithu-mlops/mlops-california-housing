import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

RAW_DATA_PATH = "C:/docs_personal/docs/mtech docs/semester_3/MLOPs/assignment1/mlops-california-housing/data/raw/housing.csv"
PROCESSED_DIR = "C:/docs_personal/docs/mtech docs/semester_3/MLOPs/assignment1/mlops-california-housing/data/processed"
PROCESSED_FILE = os.path.join(PROCESSED_DIR, "housing_preprocessed.csv")

def preprocess():
    # Load raw data
    print("Loading raw data...")
    df = pd.read_csv(RAW_DATA_PATH)

    # Remove duplicates
    df = df.drop_duplicates()

    # Handle missing values (fill with median for numeric columns)
    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # Standardize features (excluding target column)
    target_col = "MedHouseVal"
    features = df.drop(columns=[target_col])
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    processed_df = pd.DataFrame(scaled_features, columns=features.columns)
    processed_df[target_col] = df[target_col].values

    # Save processed data
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    processed_df.to_csv(PROCESSED_FILE, index=False)
    print(f"Processed data saved to {PROCESSED_FILE}")

if __name__ == "__main__":
    preprocess()