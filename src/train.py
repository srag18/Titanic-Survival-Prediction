from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from src.data_loader import load_data
from src.preprocessing import (
    clean_data,
    get_column_types,
    build_preprocessor,
)
from sklearn.metrics import classification_report 
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
import joblib


if __name__ == "__main__":
    df_train, df_test = load_data()

    df_train = clean_data(df_train)
    df_test = clean_data(df_test)

    X = df_train.drop(columns="Survived")
    y = df_train["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    num_cols, cat_cols = get_column_types(X_train)

    preprocessor = build_preprocessor(num_cols, cat_cols)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(
            random_state=42,
            eval_metric="logloss"
        ),
    }
    for name, classifier in models.items():

        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        

        predictions = model.predict(X_test)
        report = classification_report(y_test, predictions)

        print(f"\n{name}")
        print(classification_report(y_test, predictions))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions
        )

        plt.title(name)

        plt.close()
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="f1"
        )

        print(f"CV F1 Mean: {cv_scores.mean():.4f}") 
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="f1"
        )

        print(f"CV F1 Mean: {cv_scores.mean():.4f}")
# logistic_params = {
#     "classifier__C": [0.01, 0.1, 1, 10, 100],
#     "classifier__max_iter": [100, 500, 1000],
# }
xgb_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [3, 5],
    "classifier__learning_rate": [0.05, 0.1],
}
# logistic_pipeline = Pipeline(
#     steps=[
#         ("preprocessor", preprocessor),
#         ("classifier", LogisticRegression(random_state=42))
#     ]
# )

# logistic_grid = GridSearchCV(
#     estimator=logistic_pipeline,
#     param_grid=logistic_params,
#     cv=5,
#     scoring="f1",
#     n_jobs=-1
# )

# logistic_grid.fit(X_train, y_train)
# print("Done")
# print(logistic_grid.best_score_)
# print(logistic_grid.best_params_)


xgb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                random_state=42,
                eval_metric="logloss"
            )
        )
    ]
)


xgb_grid = GridSearchCV(
    estimator=xgb_pipeline,
    param_grid=xgb_params,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

xgb_grid.fit(X_train, y_train)

print("Done")

print(xgb_grid.best_score_)
print(xgb_grid.best_params_)
best_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                random_state=42,
                C=10,
                max_iter=100
            )
        )
    ]
)

best_model.fit(X_train, y_train)
from .config import MODEL_PATH

joblib.dump(best_model, MODEL_PATH)

print(f"Model saved to {MODEL_PATH}")