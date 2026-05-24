import pandas as pd
import requests
import io
import os

DATASET_URL = "https://raw.githubusercontent.com/atulpatelDS/Data_Files/master/Loan_Dataset/loan_data_set.csv"
DATA_PATH = "ml/data"
DATA_FILE = os.path.join(DATA_PATH, "loan_data.csv")

def download_data():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
    
    if not os.path.exists(DATA_FILE):
        print(f"Downloading dataset from {DATASET_URL}...")
        response = requests.get(DATASET_URL)
        response.raise_for_status()
        with open(DATA_FILE, "wb") as f:
            f.write(response.content)
        print(f"Dataset downloaded to {DATA_FILE}")
    else:
        print(f"Dataset already exists at {DATA_FILE}")

def load_data():
    if not os.path.exists(DATA_FILE):
        download_data()
    return pd.read_csv(DATA_FILE)

if __name__ == "__main__":
    download_data()
    df = load_data()
    print("Dataset Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head())
