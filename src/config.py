import os

# Data paths
DATASET_PATH = os.path.expanduser("~/.cache/kagglehub/datasets/hernan4444/anime-recommendation-database-2020/versions/7")
ANIME_FILE = os.path.join(DATASET_PATH, "anime.csv")
ANIME_SYNOPSIS_FILE = os.path.join(DATASET_PATH, "anime_with_synopsis.csv")
RATINGS_FILE = os.path.join(DATASET_PATH, "rating_complete.csv")

PROCESSED_DATA_DIR = "data"
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Sampling
SAMPLE_RATINGS = 5000000  
SAMPLE_USERS = None
MIN_RATINGS_PER_USER = 10
MIN_RATINGS_PER_ANIME = 5

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Model hyperparameters
N_FACTORS = 100
N_EPOCHS = 20
LR_ALL = 0.005
REG_ALL = 0.02

# Content filtering
MAX_FEATURES = 5000
MIN_DF = 2
MAX_DF = 0.8

# Hybrid weights
COLLABORATIVE_WEIGHT = 0.6
CONTENT_WEIGHT = 0.4

TOP_N = 10
EVAL_METRICS = ['RMSE', 'MAE', 'Precision@K', 'Recall@K']
K_VALUES = [5, 10, 20]
