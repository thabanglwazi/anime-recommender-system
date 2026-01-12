import pandas as pd
import numpy as np
from typing import List, Tuple
import pickle
import config
from collaborative import CollaborativeFilteringModel
from content_based import ContentBasedModel


class HybridRecommender:
    
    def __init__(self, 
                 collaborative_model: CollaborativeFilteringModel,
                 content_model: ContentBasedModel,
                 collaborative_weight: float = 0.6,
                 content_weight: float = 0.4):
        self.collaborative_model = collaborative_model
        self.content_model = content_model
        self.collaborative_weight = collaborative_weight
        self.content_weight = content_weight
        
        if not np.isclose(collaborative_weight + content_weight, 1.0):
            raise ValueError("Weights must sum to 1.0")
        
        print(f"Initialized hybrid recommender (collab={collaborative_weight}, content={content_weight})")
    
    def predict(self, user_id: int, anime_id: int, user_ratings: pd.DataFrame) -> float:
        collab_pred = self.collaborative_model.predict(user_id, anime_id)
        
        content_pred = self.content_model.predict_rating_for_user(
            user_id, anime_id, user_ratings
        )
        
        hybrid_pred = (
            self.collaborative_weight * collab_pred +
            self.content_weight * content_pred
        )
        
        return np.clip(hybrid_pred, 1, 10)
    
    def recommend_for_user(self, 
                          user_id: int,
                          candidate_anime: List[int],
                          user_ratings: pd.DataFrame,
                          top_n: int = 10) -> List[Tuple[int, float, str]]:
        predictions = []
        
        for anime_id in candidate_anime:
            pred_rating = self.predict(user_id, anime_id, user_ratings)
            predictions.append((anime_id, pred_rating))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        top_predictions = predictions[:top_n]
        
        results = []
        for anime_id, pred_rating in top_predictions:
            if anime_id in self.content_model.anime_to_idx:
                idx = self.content_model.anime_to_idx[anime_id]
                anime_name = self.content_model.anime_features.iloc[idx]['Name']
            else:
                anime_name = f"Anime {anime_id}"
            
            results.append((anime_id, pred_rating, anime_name))
        
        return results
    
    def recommend_cold_start_user(self,
                                  favorite_anime_ids: List[int],
                                  candidate_anime: List[int],
                                  top_n: int = 10) -> List[Tuple[int, str, float]]:
        """
        Recommend anime for a cold-start user (no rating history)
        Uses content-based similarity to favorite anime
        
        Args:
            favorite_anime_ids: List of anime IDs the user likes
            candidate_anime: List of candidate anime IDs
            top_n: Number of recommendations
            
        Returns:
            List of (anime_id, anime_name, similarity_score) tuples
        """
        print(f"Generating cold-start recommendations based on {len(favorite_anime_ids)} favorites...")
        
        # For each candidate anime, compute average similarity to favorites
        similarities = []
        
        for anime_id in candidate_anime:
            if anime_id in favorite_anime_ids:
                continue  # Skip already favorited anime
            
            if anime_id not in self.content_model.anime_to_idx:
                continue
            
            # Compute average similarity to favorites
            sim_scores = []
            for fav_id in favorite_anime_ids:
                if fav_id in self.content_model.anime_to_idx:
                    fav_idx = self.content_model.anime_to_idx[fav_id]
                    anime_idx = self.content_model.anime_to_idx[anime_id]
                    sim = self.content_model.similarity_matrix[anime_idx, fav_idx]
                    sim_scores.append(sim)
            
            if sim_scores:
                avg_sim = np.mean(sim_scores)
                anime_name = self.content_model.anime_features[
                    self.content_model.anime_features['MAL_ID'] == anime_id
                ]['Name'].iloc[0]
                similarities.append((anime_id, anime_name, avg_sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[2], reverse=True)
        
        return similarities[:top_n]
    
    def save(self, filepath: str):
        """Save hybrid model configuration"""
        config_data = {
            'collaborative_weight': self.collaborative_weight,
            'content_weight': self.content_weight
        }
        with open(filepath, 'wb') as f:
            pickle.dump(config_data, f)
        print(f"Hybrid model config saved to {filepath}")


def create_hybrid_recommender(collaborative_model: CollaborativeFilteringModel,
                              content_model: ContentBasedModel,
                              collaborative_weight: float = None,
                              content_weight: float = None) -> HybridRecommender:
    """
    Create a hybrid recommender system
    
    Args:
        collaborative_model: Trained collaborative filtering model
        content_model: Trained content-based model
        collaborative_weight: Weight for collaborative predictions (default from config)
        content_weight: Weight for content-based predictions (default from config)
        
    Returns:
        HybridRecommender instance
    """
    if collaborative_weight is None:
        collaborative_weight = config.COLLABORATIVE_WEIGHT
    if content_weight is None:
        content_weight = config.CONTENT_WEIGHT
    
    return HybridRecommender(
        collaborative_model=collaborative_model,
        content_model=content_model,
        collaborative_weight=collaborative_weight,
        content_weight=content_weight
    )


if __name__ == "__main__":
    from data_loader import load_all_data
    from preprocessing import preprocess_all_data
    from collaborative import train_collaborative_model
    from content_based import train_content_based_model
    
    # Load and preprocess data
    print("Loading data...")
    anime, anime_synopsis, ratings = load_all_data(sample_ratings=100000)
    
    print("\nPreprocessing...")
    anime_clean, synopsis_clean, train_df, test_df, mappings = preprocess_all_data(
        anime, anime_synopsis, ratings
    )
    
    # Train collaborative model
    print("\n" + "="*60)
    print("TRAINING COLLABORATIVE MODEL")
    print("="*60)
    collab_model = train_collaborative_model(train_df, model_type='svd')
    
    # Train content-based model
    print("\n" + "="*60)
    print("TRAINING CONTENT-BASED MODEL")
    print("="*60)
    content_model = train_content_based_model(anime_clean, synopsis_clean)
    
    # Create hybrid recommender
    print("\n" + "="*60)
    print("CREATING HYBRID RECOMMENDER")
    print("="*60)
    hybrid = create_hybrid_recommender(collab_model, content_model)
    
    # Test recommendations
    print("\n" + "="*60)
    print("TESTING RECOMMENDATIONS")
    print("="*60)
    
    test_user = train_df['user_id'].iloc[0]
    print(f"\nGenerating recommendations for user {test_user}...")
    
    # Get anime user hasn't rated
    user_rated = set(train_df[train_df['user_id'] == test_user]['anime_id'])
    all_anime = set(train_df['anime_id'].unique())
    candidate_anime = list(all_anime - user_rated)[:100]  # Sample candidates
    
    recommendations = hybrid.recommend_for_user(
        test_user,
        candidate_anime,
        train_df,
        top_n=10
    )
    
    print(f"\nTop 10 recommendations for user {test_user}:")
    for i, (anime_id, rating, name) in enumerate(recommendations, 1):
        print(f"{i}. {name} (ID={anime_id}) - Predicted Rating: {rating:.2f}")
