import pandas as pd
import numpy as np
from typing import Tuple, Optional
import config


def load_anime_metadata() -> pd.DataFrame:
    print("Loading anime metadata...")
    anime = pd.read_csv(config.ANIME_FILE)
    print(f"Loaded {len(anime):,} anime titles")
    return anime


def load_anime_synopsis() -> pd.DataFrame:
    print("Loading anime synopsis data...")
    anime_synopsis = pd.read_csv(config.ANIME_SYNOPSIS_FILE)
    print(f"Loaded {len(anime_synopsis):,} anime with synopsis")
    return anime_synopsis


def load_ratings(sample_size: Optional[int] = None) -> pd.DataFrame:
    print("Loading user ratings...")
    
    if sample_size:
        ratings = pd.read_csv(config.RATINGS_FILE, nrows=sample_size)
    else:
        ratings = pd.read_csv(config.RATINGS_FILE)
    
    print(f"Loaded {len(ratings):,} ratings")
    print(f"Unique users: {ratings['user_id'].nunique():,}")
    print(f"Unique anime: {ratings['anime_id'].nunique():,}")
    
    return ratings


def filter_sparse_data(ratings: pd.DataFrame, 
                       min_user_ratings: int = 10,
                       min_anime_ratings: int = 5) -> pd.DataFrame:
    print(f"\nFiltering sparse data...")
    print(f"Original shape: {ratings.shape}")
    
    user_counts = ratings['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_user_ratings].index
    ratings = ratings[ratings['user_id'].isin(valid_users)]
    
    anime_counts = ratings['anime_id'].value_counts()
    valid_anime = anime_counts[anime_counts >= min_anime_ratings].index
    ratings = ratings[ratings['anime_id'].isin(valid_anime)]
    
    print(f"Filtered shape: {ratings.shape}")
    print(f"Unique users: {ratings['user_id'].nunique():,}")
    print(f"Unique anime: {ratings['anime_id'].nunique():,}")
    
    return ratings


def create_user_item_matrix(ratings: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\nCreating user-item matrix...")
    
    user_item_matrix = ratings.pivot_table(
        index='user_id',
        columns='anime_id',
        values='rating',
        fill_value=0
    )
    
    print(f"Matrix shape: {user_item_matrix.shape}")
    sparsity = 1 - (len(ratings) / (user_item_matrix.shape[0] * user_item_matrix.shape[1]))
    print(f"Sparsity: {sparsity:.2%}")
    
    return user_item_matrix, ratings


def load_all_data(sample_ratings: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    anime = load_anime_metadata()
    anime_synopsis = load_anime_synopsis()
    ratings = load_ratings(sample_ratings)
    
    ratings = filter_sparse_data(
        ratings,
        min_user_ratings=config.MIN_RATINGS_PER_USER,
        min_anime_ratings=config.MIN_RATINGS_PER_ANIME
    )
    
    return anime, anime_synopsis, ratings


if __name__ == "__main__":
    anime, anime_synopsis, ratings = load_all_data(sample_ratings=100000)
    
    print("\n" + "="*60)
    print("DATA SUMMARY")
    print("="*60)
    print(f"Anime: {len(anime):,}")
    print(f"With synopsis: {len(anime_synopsis):,}")
    print(f"Ratings: {len(ratings):,}")
    print(f"Users: {ratings['user_id'].nunique():,}")
    print(f"Unique anime: {ratings['anime_id'].nunique():,}")
    print(f"Avg rating: {ratings['rating'].mean():.2f}")

