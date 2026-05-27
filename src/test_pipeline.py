import os
import sys
sys.path.append(os.path.dirname(__file__))

from pipeline import bnpl_training_pipeline

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv")
    print("This script is intended to run the ZenML pipeline once the environment is configured.")
    print(f"Data path: {data_path}")
    print("Run `python src/pipeline.py` after installing all dependencies and initializing ZenML.")
