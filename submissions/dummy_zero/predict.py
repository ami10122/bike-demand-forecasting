import joblib
import numpy as np
import pandas as pd

from base_model import BaseModel
from model import BikeDemandModel


class Model(BaseModel):
    def __init__(self):
        self.model = BikeDemandModel()

    def load(self, weights_path: str) -> None:
        joblib.load(weights_path)

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(test_df)
