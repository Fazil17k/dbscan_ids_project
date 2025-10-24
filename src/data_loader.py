import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    """Load dataset from CSV"""
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        raise RuntimeError(f"Error loading {path}: {e}")
