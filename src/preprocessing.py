import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple
import config


def clean_anime_data(anime: pd.DataFrame) -> pd.DataFrame:
    print("Cleaning anime data...")
    
    anime['Score'] = pd.to_numeric(anime['Score'], errors='coerce')
    
    anime['Episodes'] = pd.to_numeric(anime['Episodes'], errors='coerce')
    
    anime['Genres'] = anime['Genres'].fillna('Unknown')
    
    anime['genre_list'] = anime['Genres'].apply(lambda x: [g.strip() for g in str(x).split(',')])
    
    anime['Type'] = anime['Type'].fillna('Unknown')
    
    print(f"Cleaned {len(anime):,} anime records")
    return anime


def clean_synopsis_data(anime_synopsis: pd.DataFrame) -> pd.DataFrame:
    print("Cleaning synopsis data...")
    
    anime_synopsis['sypnopsis'] = anime_synopsis['sypnopsis'].fillna('')
    
    anime_synopsis['synopsis_clean'] = anime_synopsis['sypnopsis'].str.lower()
    anime_synopsis['synopsis_clean'] = anime_synopsis['synopsis_clean'].str.replace(r'[^\w\s]', ' ', regex=True)
    anime_synopsis['synopsis_clean'] = anime_synopsis['synopsis_clean'].str.replace(r'\s+', ' ', regex=True)
    
    print(f"Cleaned {len(anime_synopsis):,} synopsis records")
    return anime_synopsis


def prepare_ratings_data(ratings: pd.DataFrame) -> pd.DataFrame:
    print("Preparing ratings data...")
    
    initial_len = len(ratings)
    ratings = ratings[(ratings['rating'] >= 1) & (ratings['rating'] <= 10)]
    removed = initial_len - len(ratings)
    
    if removed > 0:
        print(f"Removed {removed:,} invalid ratings")
    
    ratings = ratings.sort_values('user_id').reset_index(drop=True)
    
    print(f"Prepared {len(ratings):,} ratings")
    return ratings


def split_data(ratings: pd.DataFrame, 
               test_size: float = 0.2,
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"\nSplitting data: {1-test_size:.0%} train, {test_size:.0%} test...")
    
    train_df, test_df = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state,
        stratify=None  # Could stratify by rating or user_id if needed
    )
    
    print(f"Train set: {len(train_df):,} ratings")
    print(f"Test set: {len(test_df):,} ratings")
    
    # Check if all users and anime in test set exist in train set
    train_users = set(train_df['user_id'].unique())
    train_anime = set(train_df['anime_id'].unique())
    test_users = set(test_df['user_id'].unique())
    test_anime = set(test_df['anime_id'].unique())
    
    new_users = len(test_users - train_users)
    new_anime = len(test_anime - train_anime)
    
    if new_users > 0:
        print(f"Warning: {new_users} users in test set not in train set")
    if new_anime > 0:
        print(f"Warning: {new_anime} anime in test set not in train set")
    
    return train_df, test_df


def create_mappings(ratings: pd.DataFrame) -> Tuple[dict, dict, dict, dict]:
    unique_users = sorted(ratings['user_id'].unique())
    unique_anime = sorted(ratings['anime_id'].unique())
    
    user_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
    idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}
    
    anime_to_idx = {anime_id: idx for idx, anime_id in enumerate(unique_anime)}
    idx_to_anime = {idx: anime_id for anime_id, idx in anime_to_idx.items()}
    
    print(f"\nCreated mappings for {len(user_to_idx):,} users and {len(anime_to_idx):,} anime")
    
    return user_to_idx, idx_to_user, anime_to_idx, idx_to_anime


def preprocess_all_data(anime: pd.DataFrame, 
                       anime_synopsis: pd.DataFrame, 
                       ratings: pd.DataFrame) -> Tuple:
    print("="*60)
    print("PREPROCESSING PIPELINE")
    print("="*60)
    
    anime_clean = clean_anime_data(anime)
    synopsis_clean = clean_synopsis_data(anime_synopsis)
    ratings_clean = prepare_ratings_data(ratings)
    
    train_df, test_df = split_data(
        ratings_clean,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )
    
    mappings = create_mappings(ratings_clean)
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)
    
    return anime_clean, synopsis_clean, train_df, test_df, mappings


if __name__ == "__main__":
    from data_loader import load_all_data
    
    anime, anime_synopsis, ratings = load_all_data(sample_ratings=100000)
    
    anime_clean, synopsis_clean, train_df, test_df, mappings = preprocess_all_data(
        anime, anime_synopsis, ratings
    )
    
    print("\\nDone!")
