import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error
import config


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return mean_absolute_error(y_true, y_pred)


def precision_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    recommended_at_k = recommended[:k]
    relevant_set = set(relevant)
    
    hits = len(set(recommended_at_k) & relevant_set)
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    recommended_at_k = recommended[:k]
    relevant_set = set(relevant)
    
    if len(relevant_set) == 0:
        return 0.0
    
    hits = len(set(recommended_at_k) & relevant_set)
    return hits / len(relevant_set)


def f1_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    prec = precision_at_k(recommended, relevant, k)
    rec = recall_at_k(recommended, relevant, k)
    
    if prec + rec == 0:
        return 0.0
    
    return 2 * (prec * rec) / (prec + rec)


def ndcg_at_k(recommended: List[Tuple[int, float]], 
              relevant: Dict[int, float], 
              k: int) -> float:
    recommended_at_k = recommended[:k]
    
    # Calculate DCG
    dcg = 0.0
    for i, (anime_id, _) in enumerate(recommended_at_k, 1):
        if anime_id in relevant:
            rel = relevant[anime_id]
            dcg += rel / np.log2(i + 1)
    
    # Calculate ideal DCG
    ideal_ratings = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(rel / np.log2(i + 1) for i, rel in enumerate(ideal_ratings, 1))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def evaluate_predictions(test_df: pd.DataFrame, 
                        predictions: np.ndarray) -> Dict[str, float]:
    """
    Evaluate prediction accuracy
    
    Args:
        test_df: Test DataFrame with true ratings
        predictions: Array of predicted ratings
def evaluate_predictions(test_df: pd.DataFrame, predictions: np.ndarray) -> Dict[str, float]:
    y_true = test_df['rating'].values
    y_pred = predictions
    
    metrics = {
        'RMSE': calculate_rmse(y_true, y_pred),
        'MAE': calculate_mae(y_true, y_pred)
    }
    
    return metrics


def evaluate_recommendations(model,
                            test_users: List[int],
                            train_df: pd.DataFrame,
                            test_df: pd.DataFrame,
                            candidate_anime: List[int],
                            k_values: List[int] = [5, 10, 20],
                            rating_threshold: float = 7.0) -> Dict:
    print(f"\nEvaluating recommendations for {len(test_users)} users...")
    
    results = {k: {'precision': [], 'recall': [], 'f1': []} for k in k_values}
    
    for i, user_id in enumerate(test_users):
        if (i + 1) % 50 == 0:
            print(f"Evaluated {i + 1}/{len(test_users)} users...")
        
        user_test = test_df[test_df['user_id'] == user_id]
        
        if len(user_test) == 0:
            continue
        
        relevant_anime = user_test[user_test['rating'] >= rating_threshold]['anime_id'].tolist()
        
        if len(relevant_anime) == 0:
            continue
        
        user_rated = set(train_df[train_df['user_id'] == user_id]['anime_id'])
        
        user_candidates = [a for a in candidate_anime if a not in user_rated]
        
        if len(user_candidates) == 0:
            continue
        
        try:
            if hasattr(model, 'recommend_for_user'):
                recs = model.recommend_for_user(user_id, user_candidates[:500], train_df, top_n=max(k_values))
                recommended_ids = [anime_id for anime_id, _, _ in recs] if len(recs) > 0 and len(recs[0]) == 3 else [anime_id for anime_id, _ in recs]
            else:
                recs = model.recommend_for_user(user_id, user_candidates[:500], top_n=max(k_values))
                recommended_ids = [anime_id for anime_id, _ in recs]
        except Exception as e:
            continue
        
        for k in k_values:
            prec = precision_at_k(recommended_ids, relevant_anime, k)
            rec = recall_at_k(recommended_ids, relevant_anime, k)
            f1 = f1_at_k(recommended_ids, relevant_anime, k)
            
            results[k]['precision'].append(prec)
            results[k]['recall'].append(rec)
            results[k]['f1'].append(f1)
    
    avg_results = {}
    for k in k_values:
        avg_results[f'Precision@{k}'] = np.mean(results[k]['precision']) if results[k]['precision'] else 0.0
        avg_results[f'Recall@{k}'] = np.mean(results[k]['recall']) if results[k]['recall'] else 0.0
        avg_results[f'F1@{k}'] = np.mean(results[k]['f1']) if results[k]['f1'] else 0.0
    
    return avg_results


def print_evaluation_results(metrics: Dict[str, float]):
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    for metric_name, value in metrics.items():
        print(f"{metric_name:.<40} {value:.4f}")
    
    print("="*60)


if __name__ == "__main__":
    y_true = np.array([1, 2, 3, 4, 5])
    y_pred = np.array([1.1, 2.2, 2.9, 4.1, 4.8])
    
    print(f"RMSE: {calculate_rmse(y_true, y_pred):.4f}")
    print(f"MAE: {calculate_mae(y_true, y_pred):.4f}")
    
    recommended = [1, 2, 3, 4, 5]
    relevant = [2, 4, 6, 8, 10]
    
    print(f"Precision@5: {precision_at_k(recommended, relevant, 5):.4f}")
    print(f"Recall@5: {recall_at_k(recommended, relevant, 5):.4f}")
    print(f"F1@5: {f1_at_k(recommended, relevant, 5):.4f}")
