import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD, SVDpp, NMF
from surprise.model_selection import cross_validate
from typing import Tuple, List
import pickle
import config


class CollaborativeFilteringModel:
    
    def __init__(self, model_type='svd', n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02):
        self.model_type = model_type
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.model = None
        
        if model_type == 'svd':
            self.model = SVD(
                n_factors=n_factors,
                n_epochs=n_epochs,
                lr_all=lr_all,
                reg_all=reg_all,
                random_state=config.RANDOM_STATE,
                verbose=True
            )
        elif model_type == 'svdpp':
            self.model = SVDpp(
                n_factors=n_factors,
                n_epochs=n_epochs,
                lr_all=lr_all,
                reg_all=reg_all,
                random_state=config.RANDOM_STATE,
                verbose=True
            )
        elif model_type == 'nmf':
            self.model = NMF(
                n_factors=n_factors,
                n_epochs=n_epochs,
                random_state=config.RANDOM_STATE,
                verbose=True
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        print(f"Initialized {model_type.upper()} model")
    
    def prepare_surprise_data(self, ratings_df: pd.DataFrame) -> Dataset:
        reader = Reader(rating_scale=(1, 10))
        data = Dataset.load_from_df(
            ratings_df[['user_id', 'anime_id', 'rating']],
            reader
        )
        return data
    
    def train(self, train_df: pd.DataFrame):
        print(f"\nTraining {self.model_type.upper()} model...")
        print(f"Training set size: {len(train_df):,} ratings")
        
        train_data = self.prepare_surprise_data(train_df)
        trainset = train_data.build_full_trainset()
        
        self.model.fit(trainset)
        
        print("Done!")
    
    def predict(self, user_id: int, anime_id: int) -> float:
        prediction = self.model.predict(user_id, anime_id)
        return prediction.est
    
    def predict_batch(self, user_anime_pairs: List[Tuple[int, int]]) -> np.ndarray:
        predictions = []
        for user_id, anime_id in user_anime_pairs:
            pred = self.predict(user_id, anime_id)
            predictions.append(pred)
        return np.array(predictions)
    
    def recommend_for_user(self, user_id: int, anime_ids: List[int], top_n: int = 10) -> List[Tuple[int, float]]:
        predictions = []
        for anime_id in anime_ids:
            pred_rating = self.predict(user_id, anime_id)
            predictions.append((anime_id, pred_rating))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:top_n]
    
    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {filepath}")


def train_collaborative_model(train_df: pd.DataFrame, 
                              model_type: str = 'svd',
                              save_path: str = None) -> CollaborativeFilteringModel:
    model = CollaborativeFilteringModel(
        model_type=model_type,
        n_factors=config.N_FACTORS,
        n_epochs=config.N_EPOCHS,
        lr_all=config.LR_ALL,
        reg_all=config.REG_ALL
    )
    
    model.train(train_df)
    
    if save_path:
        model.save(save_path)
    
    return model


if __name__ == "__main__":
    from data_loader import load_all_data
    from preprocessing import preprocess_all_data
    
    # Load and preprocess data
    print("Loading data...")
    anime, anime_synopsis, ratings = load_all_data(sample_ratings=100000)
    
    print("\nPreprocessing...")
    anime_clean, synopsis_clean, train_df, test_df, mappings = preprocess_all_data(
        anime, anime_synopsis, ratings
    )
    
    # Train model
    print("\n" + "="*60)
    print("COLLABORATIVE FILTERING")
    print("="*60)
    
    model = train_collaborative_model(train_df, model_type='svd')
    
    # Test prediction
    print("\nTesting prediction...")
    test_sample = test_df.head(5)
    for _, row in test_sample.iterrows():
        pred = model.predict(row['user_id'], row['anime_id'])
        print(f"User {row['user_id']}, Anime {row['anime_id']}: "
              f"Actual={row['rating']}, Predicted={pred:.2f}")
