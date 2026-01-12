import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import argparse
from src import config
from src.collaborative import CollaborativeFilteringModel
from src.content_based import ContentBasedModel
from src.hybrid import HybridRecommender


def load_models():
    print("Loading models...")
    
    # Load collaborative model
    collab_model = CollaborativeFilteringModel()
    collab_model.load(os.path.join(config.MODEL_DIR, 'collaborative_model.pkl'))
    
    # Load content-based model
    content_model = ContentBasedModel()
    content_model.load(os.path.join(config.MODEL_DIR, 'content_model.pkl'))
    
    # Create hybrid
    hybrid = HybridRecommender(
        collab_model,
        content_model,
        config.COLLABORATIVE_WEIGHT,
        config.CONTENT_WEIGHT
    )
    
    print("Models loaded successfully!")
    return hybrid


def load_training_data():
    print("Loading training data...")
    train_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'train.csv'))
    anime_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'anime_clean.csv'))
    print(f"Loaded {len(train_df):,} training ratings")
    return train_df, anime_df


def recommend_for_user(user_id: int, hybrid_model, train_df, anime_df, top_n: int = 10):
    
    if user_id not in train_df['user_id'].values:
        print(f"Error: User {user_id} not found in training data")
        return
    
    print(f"\nRecommendations for User {user_id}")
    print("="*60)
    
    # Get user's rating history
    user_history = train_df[train_df['user_id'] == user_id].merge(
        anime_df[['MAL_ID', 'Name', 'Genres']], 
        left_on='anime_id', 
        right_on='MAL_ID',
        how='left'
    ).sort_values('rating', ascending=False)
    
    print(f"\nTop rated by user:")
    for i, row in user_history.head(5).iterrows():
        print(f"  {row['Name']} - {row['rating']}/10")
    
    # Get candidates (anime user hasn't rated)
    user_rated = set(train_df[train_df['user_id'] == user_id]['anime_id'])
    all_anime = set(train_df['anime_id'].unique())
    candidates = list(all_anime - user_rated)
    
    # Generate recommendations
    recommendations = hybrid_model.recommend_for_user(
        user_id,
        candidates,
        train_df,
        top_n=top_n
    )
    
    print(f"\nTop {top_n} Recommendations:")
    
    for i, (anime_id, pred_rating, name) in enumerate(recommendations, 1):
        # Get genre info
        anime_info = anime_df[anime_df['MAL_ID'] == anime_id]
        if not anime_info.empty:
            genres = anime_info['Genres'].iloc[0]
            anime_type = anime_info['Type'].iloc[0]
            print(f"{i:2d}. {name} ({pred_rating:.2f}/10)")
            print(f"    {anime_type} | {genres}")
            print()


def recommend_similar_anime(anime_name: str, hybrid_model, anime_df, top_n: int = 10):
    
    anime_match = anime_df[anime_df['Name'].str.contains(anime_name, case=False, na=False)]
    
    if anime_match.empty:
        print(f"Error: No anime found matching '{anime_name}'")
        return
    
    if len(anime_match) > 1:
        print(f"Multiple anime found matching '{anime_name}':")
        for i, row in anime_match.head(5).iterrows():
            print(f"  {i}. {row['Name']} (ID: {row['MAL_ID']})")
        return
    
    anime_id = anime_match['MAL_ID'].iloc[0]
    anime_title = anime_match['Name'].iloc[0]
    
    print(f"\nSimilar to: {anime_title}")
    
    # Get similar anime
    similar = hybrid_model.content_model.get_similar_anime(anime_id, top_n=top_n)
    
    print(f"\nTop {top_n} similar:")
    for i, (sim_anime_id, sim_name, similarity) in enumerate(similar, 1):
        anime_info = anime_df[anime_df['MAL_ID'] == sim_anime_id]
        if not anime_info.empty:
            genres = anime_info['Genres'].iloc[0]
            anime_type = anime_info['Type'].iloc[0]
            print(f"{i:2d}. {sim_name}")
            print(f"    Similarity: {similarity:.3f}")
            print(f"    Type: {anime_type} | Genres: {genres}")
            print()


def main():
    parser = argparse.ArgumentParser(description='Anime Recommender System')
    parser.add_argument('--mode', type=str, choices=['user', 'similar'], required=True,
                       help='Recommendation mode: "user" for user-based, "similar" for similar anime')
    parser.add_argument('--user_id', type=int, help='User ID for user-based recommendations')
    parser.add_argument('--anime', type=str, help='Anime name for similarity search')
    parser.add_argument('--top_n', type=int, default=10, help='Number of recommendations')
    
    args = parser.parse_args()
    
    # Load models and data
    hybrid_model = load_models()
    train_df, anime_df = load_training_data()
    
    # Generate recommendations based on mode
    if args.mode == 'user':
        if args.user_id is None:
            print("Error: --user_id required for user mode")
            return
        recommend_for_user(args.user_id, hybrid_model, train_df, anime_df, args.top_n)
    
    elif args.mode == 'similar':
        if args.anime is None:
            print("Error: --anime required for similar mode")
            return
        recommend_similar_anime(args.anime, hybrid_model, anime_df, args.top_n)


if __name__ == "__main__":
    main()
