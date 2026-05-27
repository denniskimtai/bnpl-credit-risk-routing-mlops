import pandas as pd
from zenml import step
from typing import Tuple
import logging

logger = logging.getLogger(__name__)

@step
def data_loader(data_path: str) -> Tuple[pd.DataFrame, dict]:
    """
    Load and validate the BNPL credit risk dataset.

    Args:
        data_path: Path to the CSV file

    Returns:
        Tuple of (validated DataFrame, validation report dict)
    """
    logger.info(f"Loading data from {data_path}")

    # Load data
    df = pd.read_csv(data_path)

    # Basic validation
    validation_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': df.duplicated().sum(),
        'target_distribution': df['default_flag'].value_counts().to_dict(),
        'data_types': df.dtypes.to_dict()
    }

    # Check for critical issues
    if df['default_flag'].isnull().any():
        raise ValueError("Target variable 'default_flag' has missing values")

    if validation_report['duplicates'] > 0:
        logger.warning(f"Found {validation_report['duplicates']} duplicate rows")

    # Log summary
    logger.info(f"Dataset loaded: {validation_report['total_rows']} rows, {validation_report['total_columns']} columns")
    logger.info(f"Target distribution: {validation_report['target_distribution']}")

    return df, validation_report