from pathlib import Path
# project root
BASE_DIR = Path(__file__).resolve().parent.parent
# data
DATA_DIR = BASE_DIR / "data"

TRAIN_DATA_PATH = DATA_DIR / "train.csv" 

TEST_DATA_PATH =DATA_DIR / "test.csv" 

#models
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "model.pkl"
