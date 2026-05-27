#!/usr/bin/env python3
"""
Simple test script for the data loader step.
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from steps.data_loader import data_loader

def test_data_loader():
    data_path = "../../data/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv"
    df, report = data_loader(data_path)

    print("Data loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target distribution: {report['target_distribution']}")
    print(f"Missing values: {sum(report['missing_values'].values())}")

    return df, report

if __name__ == "__main__":
    test_data_loader()