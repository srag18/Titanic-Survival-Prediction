# Titanic Survival Prediction 

A Machine Learning project that predicts whether a passenger survived the Titanic disaster using demographic and ticket information.

The project includes:

- Data preprocessing
- Feature engineering
- Model comparison
- Hyperparameter tuning
- FastAPI deployment
- Interactive Swagger API documentation

---

## Project Structure

```text
titanic/
│
├── app/
│   ├── main.py
│   ├── predictor.py
│   └── schema.py
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── models/
│   └── model.pkl
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

---

## Dataset

Dataset: Titanic - Machine Learning from Disaster (Kaggle)

Target:

- Survived
  - 0 → Did not survive
  - 1 → Survived

---

## Features Used

- Pclass
- Sex
- Age
- SibSp
- Parch
- Fare
- Embarked
- Title (Extracted from Name)

Removed features:

- PassengerId
- Name
- Ticket
- Cabin

---

## Data Preprocessing

The preprocessing pipeline performs:

- Missing value imputation
- Standard Scaling for numerical features
- One-Hot Encoding for categorical features
- Feature engineering (Title extraction)

Implemented using:

- Pipeline
- ColumnTransformer

---

## Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- 5-Fold Cross Validation


---

## Best Model

After model comparison and hyperparameter tuning:

**Logistic Regression**

Best Parameters:

```python
C = 10
max_iter = 100
```

Cross Validation F1 Score:

```
0.7626
```

---

## API

The trained model is deployed using FastAPI.

Available endpoints:

### GET /

Returns API status.

Example response:

```json
{
  "message": "Titanic Model API"
}
```

---

### POST /predict

Example request:

```json
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Embarked": "S",
  "Title": "Mr"
}
```

Example response:

```json
{
  "prediction": 0
}
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- FastAPI
- Pydantic
- Joblib
- Uvicorn

---

## Installation

Clone the repository:

```bash
git clone <your_repository_link>
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

Windows

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Train the Model

```bash
python -m src.train
```

---

## Run the API

```bash
uvicorn app.main:app --reload
```

Swagger UI:

```
http://127.0.0.1:8000/docs
```

---

## Future Improvements

- Docker support
- Cloud deployment
- CI/CD pipeline
- Better feature engineering
- Model monitoring
