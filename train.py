import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
from src import config
from src.data_loader import load_all_data
from src.preprocessing import preprocess_all_data
from src.collaborative import train_collaborative_model
from src.content_based import train_content_based_model
from src.hybrid import create_hybrid_recommender
from src.evaluation import evaluate_predictions, evaluate_recommendations, print_evaluation_results


def main():
    print("="*60)
    print("TRAINING ANIME RECOMMENDER")
    print("="*60)
    
    # 1. Load data
    print("\n" + "="*70)
    print("STEP 1: LOADING DATA")
    print("="*70)
    anime, anime_synopsis, ratings = load_all_data(
        sample_ratings=config.SAMPLE_RATINGS
    )
    
    print("\n" + "="*60)
    print("PREPROCESSING")
    print("="*60)
    anime_clean, synopsis_clean, train_df, test_df, mappings = preprocess_all_data(
        anime, anime_synopsis, ratings
    )
    
    print("\nSaving processed data...")
    train_df.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'train.csv'), index=False)
    test_df.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'test.csv'), index=False)
    anime_clean.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'anime_clean.csv'), index=False)
    print("Saved!")
    
    # 3. Train Collaborative Filtering Model
    print("\n" + "="*70)
    print("STEP 3: TRAINING COLLABORATIVE FILTERING MODEL")
    print("="*70)
    collab_model = train_collaborative_model(
        train_df,
        model_type='svd',
        save_path=os.path.join(config.MODEL_DIR, 'collaborative_model.pkl')
    )
    
    # Evaluate collaborative model
    print("\nEvaluating collaborative model on test set...")
    test_predictions_collab = []
    for _, row in test_df.iterrows():
        pred = collab_model.predict(row['user_id'], row['anime_id'])
        test_predictions_collab.append(pred)
    
    collab_metrics = evaluate_predictions(test_df, np.array(test_predictions_collab))
    print_evaluation_results(collab_metrics)
    
    print("\n" + "="*60)
    print("TRAINING CONTENT-BASED MODEL")
    print("="*60)
    content_model = train_content_based_model(
        anime_clean,
        synopsis_clean,
        save_path=os.path.join(config.MODEL_DIR, 'content_model.pkl')
    )
    
    # Evaluate content-based model
    print("\nEvaluating content-based model on test set...")
    test_predictions_content = []
    for _, row in test_df.iterrows():
        pred = content_model.predict_rating_for_user(
            row['user_id'],
            row['anime_id'],
            train_df
        )
        test_predictions_content.append(pred)
    
    content_metrics = evaluate_predictions(test_df, np.array(test_predictions_content))
    print_evaluation_results(content_metrics)
    
    print("\n" + "="*60)
    print("CREATING HYBRID MODEL")
    print("="*60)
    hybrid_model = create_hybrid_recommender(
        collab_model,
        content_model,
        collaborative_weight=config.COLLABORATIVE_WEIGHT,
        content_weight=config.CONTENT_WEIGHT
    )
    
    # Evaluate hybrid model
    print("\nEvaluating hybrid model on test set...")
    test_predictions_hybrid = []
    for _, row in test_df.iterrows():
        pred = hybrid_model.predict(row['user_id'], row['anime_id'], train_df)
        test_predictions_hybrid.append(pred)
    
    hybrid_metrics = evaluate_predictions(test_df, np.array(test_predictions_hybrid))
    print_evaluation_results(hybrid_metrics)
    
    # 6. Recommendation Quality Evaluation
    print("\n" + "="*70)
    print("STEP 6: EVALUATING RECOMMENDATION QUALITY")
    print("="*70)
    
    # Sample test users for evaluation
    test_users = test_df['user_id'].unique()[:100]  # Evaluate on 100 users
    candidate_anime = list(train_df['anime_id'].unique())
    
    print("\nEvaluating hybrid model recommendations...")
    rec_metrics = evaluate_recommendations(
        hybrid_model,
        test_users,
        train_df,
        test_df,
        candidate_anime,
        k_values=config.K_VALUES
    )
    print_evaluation_results(rec_metrics)
    
    # 7. Generate Sample Recommendations
    print("\n" + "="*70)
    print("STEP 7: GENERATING SAMPLE RECOMMENDATIONS")
    print("="*70)
    
    sample_user = train_df['user_id'].iloc[0]
    print(f"\nGenerating recommendations for user {sample_user}...")
    
    # Get user's rated anime
    user_rated = set(train_df[train_df['user_id'] == sample_user]['anime_id'])
    user_candidates = [a for a in candidate_anime if a not in user_rated][:500]
    
    recommendations = hybrid_model.recommend_for_user(
        sample_user,
        user_candidates,
        train_df,
        top_n=10
    )
    
    print(f"\nTop 10 recommendations for user {sample_user}:")
    for i, (anime_id, rating, name) in enumerate(recommendations, 1):
        print(f"{i:2d}. {name[:50]:50s} - Predicted Rating: {rating:.2f}")
    
    # Final Summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*70)
    print(f"\nCollaborative Filtering:")
    print(f"  RMSE: {collab_metrics['RMSE']:.4f}")
    print(f"  MAE:  {collab_metrics['MAE']:.4f}")
    
    print(f"\nContent-Based Filtering:")
    print(f"  RMSE: {content_metrics['RMSE']:.4f}")
    print(f"  MAE:  {content_metrics['MAE']:.4f}")
    
    print(f"\nHybrid Model:")
    print(f"  RMSE: {hybrid_metrics['RMSE']:.4f}")
    print(f"  MAE:  {hybrid_metrics['MAE']:.4f}")
    
    print(f"\nModels saved in: {config.MODEL_DIR}")
    print(f"Processed data saved in: {config.PROCESSED_DATA_DIR}")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*70)


if __name__ == "__main__":
    main()
