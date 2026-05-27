#!/usr/bin/env python3
"""
Simple test for data loading without ZenML.
"""
import pandas as pd

def test_data_load():
    data_path = "../../data/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv"
    df = pd.read_csv(data_path)

    print("Data loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target distribution: {df['default_flag'].value_counts().to_dict()}")
    print(f"Missing values: {df.isnull().sum().sum()}")

    return df

if __name__ == "__main__":
    test_data_load()