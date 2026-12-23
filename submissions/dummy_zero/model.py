import numpy as np
import pandas as pd


class BikeDemandModel:
    def __init__(self):
        pass

    def load_artifacts(self, artifacts: dict) -> None:
        pass

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(test_df), dtype=float)
