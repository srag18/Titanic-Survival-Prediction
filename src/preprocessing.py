from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pandas as pd
from src.data_loader import load_data
import pandas as pd
from src.data_loader import load_data

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")

    df = df.drop(columns=["PassengerId", "Ticket", "Cabin", "Name"])

    return df

def get_column_types(
    df: pd.DataFrame,
    target: str = "Survived"
) -> tuple[list[str], list[str]]:

    numerical_columns = df.select_dtypes(include=["number"]).columns.tolist()

    if target in numerical_columns:
        numerical_columns.remove(target)

    categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

    return numerical_columns, categorical_columns

    












def numrical_pipline():
    numeric_pipline = Pipeline(
        steps=[
            ("imputer" , SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )
    return numeric_pipline

def categorical_pipline():
    categorical_pipeline= Pipeline(
        steps=[
            ("imputer" , SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )
    return  categorical_pipeline

def build_preprocessor(num_cols, cat_cols):
    preprocessor  = ColumnTransformer(
    transformers=[
            ("num", numrical_pipline(), num_cols),
            ("cat", categorical_pipline(), cat_cols),
        ]
    )
    return preprocessor

if __name__ == "__main__":
    df_train, df_test = load_data()

    df_train, df_test = clean_data(df_train, df_test)

    num_cols, cat_cols = get_column_types(df_train)

    preprocessor = build_preprocessor(num_cols, cat_cols)

    