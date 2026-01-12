import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple
import pickle
import config


class ContentBasedModel:
    
    def __init__(self, max_features=5000, min_df=2, max_df=0.8):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        self.anime_features = None
        self.similarity_matrix = None
        self.anime_to_idx = None
        self.idx_to_anime = None
        
        print("Initialized Content-Based model")
    
    def create_content_features(self, anime_df: pd.DataFrame, synopsis_df: pd.DataFrame) -> pd.DataFrame:
        print("Creating content features...")
        
        anime_content = anime_df.merge(
            synopsis_df[['MAL_ID', 'synopsis_clean']],
            on='MAL_ID',
            how='left'
        )
        
        anime_content['synopsis_clean'] = anime_content['synopsis_clean'].fillna('')
        
        anime_content['combined_features'] = (
            anime_content['Genres'].fillna('').str.lower() + ' ' +
            anime_content['Type'].fillna('').str.lower() + ' ' +
            anime_content['synopsis_clean']
        )
        
        anime_content['combined_features'] = anime_content['combined_features'].str.replace(',', ' ')
        anime_content['combined_features'] = anime_content['combined_features'].str.replace(r'[^\w\s]', ' ', regex=True)
        anime_content['combined_features'] = anime_content['combined_features'].str.replace(r'\s+', ' ', regex=True)
        
        print(f"Created features for {len(anime_content):,} anime")
        
        return anime_content
    
    def train(self, anime_df: pd.DataFrame, synopsis_df: pd.DataFrame):
        print("Training content-based model...")
        
        anime_content = self.create_content_features(anime_df, synopsis_df)
        
        self.anime_features = anime_content[['MAL_ID', 'Name', 'combined_features']].copy()
        
        self.anime_to_idx = {anime_id: idx for idx, anime_id in enumerate(self.anime_features['MAL_ID'])}
        self.idx_to_anime = {idx: anime_id for anime_id, idx in self.anime_to_idx.items()}
        
        print("Computing TF-IDF...")
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.anime_features['combined_features'])
        
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        
        print("Computing similarities...")
        self.similarity_matrix = cosine_similarity(tfidf_matrix)
        
        print("Done!")
        print(f"Similarity matrix shape: {self.similarity_matrix.shape}")
    
    def get_similar_anime(self, anime_id: int, top_n: int = 10) -> List[Tuple[int, str, float]]:
        if anime_id not in self.anime_to_idx:
            print(f"Anime ID {anime_id} not found in training data")
            return []
        
        idx = self.anime_to_idx[anime_id]
        similarity_scores = self.similarity_matrix[idx]
        
        similar_indices = similarity_scores.argsort()[::-1][1:top_n+1]
        
        results = []
        for sim_idx in similar_indices:
            sim_anime_id = self.idx_to_anime[sim_idx]
            sim_anime_name = self.anime_features[self.anime_features['MAL_ID'] == sim_anime_id]['Name'].iloc[0]
            sim_score = similarity_scores[sim_idx]
            results.append((sim_anime_id, sim_anime_name, sim_score))
        
        return results
    
    def predict_rating_for_user(self, user_id: int, anime_id: int, 
                                user_ratings: pd.DataFrame) -> float:
        user_rated = user_ratings[user_ratings['user_id'] == user_id]
        
        if len(user_rated) == 0:
            return 7.0
        
        if anime_id not in self.anime_to_idx:
            return user_rated['rating'].mean()
        
        idx = self.anime_to_idx[anime_id]
        
        weighted_ratings = []
        weights = []
        
        for _, row in user_rated.iterrows():
            rated_anime_id = row['anime_id']
            if rated_anime_id in self.anime_to_idx:
                rated_idx = self.anime_to_idx[rated_anime_id]
                similarity = self.similarity_matrix[idx, rated_idx]
                
                if similarity > 0:
                    weighted_ratings.append(row['rating'] * similarity)
                    weights.append(similarity)
        
        if len(weights) == 0:
            return user_rated['rating'].mean()
        
        predicted_rating = sum(weighted_ratings) / sum(weights)
        return np.clip(predicted_rating, 1, 10)
    
    def recommend_for_user(self, user_id: int, anime_ids: List[int], 
                          user_ratings: pd.DataFrame, top_n: int = 10) -> List[Tuple[int, float]]:
        predictions = []
        
        for anime_id in anime_ids:
            pred_rating = self.predict_rating_for_user(user_id, anime_id, user_ratings)
            predictions.append((anime_id, pred_rating))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:top_n]
    
    def save(self, filepath: str):
        model_data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'anime_features': self.anime_features,
            'similarity_matrix': self.similarity_matrix,
            'anime_to_idx': self.anime_to_idx,
            'idx_to_anime': self.idx_to_anime
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.anime_features = model_data['anime_features']
        self.similarity_matrix = model_data['similarity_matrix']
        self.anime_to_idx = model_data['anime_to_idx']
        self.idx_to_anime = model_data['idx_to_anime']
        
        print(f"Model loaded from {filepath}")


def train_content_based_model(anime_df: pd.DataFrame, 
                              synopsis_df: pd.DataFrame,
                              save_path: str = None) -> ContentBasedModel:
    model = ContentBasedModel(
        max_features=config.MAX_FEATURES,
        min_df=config.MIN_DF,
        max_df=config.MAX_DF
    )
    
    model.train(anime_df, synopsis_df)
    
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
    print("CONTENT-BASED FILTERING")
    print("="*60)
    
    model = train_content_based_model(anime_clean, synopsis_clean)
    
    # Test similarity
    print("\nTesting similarity for 'Cowboy Bebop' (ID=1)...")
    similar = model.get_similar_anime(1, top_n=5)
    for anime_id, name, score in similar:
        print(f"  {name} (ID={anime_id}): {score:.3f}")
