import pandas as pd
from src.config import TRAIN_DATA_PATH, TEST_DATA_PATH
def load_data() -> tuple[pd.DataFrame,pd.DataFrame]:
  df_train=pd.read_csv(TRAIN_DATA_PATH)
  df_test=pd.read_csv(TEST_DATA_PATH)
  return df_train,df_test

train_df, test_df = load_data()




