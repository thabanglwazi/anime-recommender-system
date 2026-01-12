import pandas as pd
import os

# Path to downloaded dataset
dataset_path = os.path.expanduser("~/.cache/kagglehub/datasets/hernan4444/anime-recommendation-database-2020/versions/7")

print("="*70)
print("ANIME RECOMMENDATION DATABASE 2020 - EXPLORATION")
print("="*70)

# 1. Load anime metadata
print("\n" + "="*70)
print("1. ANIME METADATA (anime.csv)")
print("="*70)
anime = pd.read_csv(os.path.join(dataset_path, "anime.csv"))
print(f"Shape: {anime.shape}")
print(f"\nColumns: {anime.columns.tolist()}")
print(f"\nFirst 5 records:")
print(anime.head())
print(f"\nData types:")
print(anime.dtypes)
print(f"\nMissing values:")
print(anime.isnull().sum())

# 2. Load anime with synopsis
print("\n" + "="*70)
print("2. ANIME WITH SYNOPSIS (anime_with_synopsis.csv)")
print("="*70)
anime_synopsis = pd.read_csv(os.path.join(dataset_path, "anime_with_synopsis.csv"))
print(f"Shape: {anime_synopsis.shape}")
print(f"\nColumns: {anime_synopsis.columns.tolist()}")
print(f"\nSample record:")
print(anime_synopsis.iloc[0])

# 3. Load user ratings (sample first 100k rows)
print("\n" + "="*70)
print("3. USER RATINGS (rating_complete.csv) - SAMPLE")
print("="*70)
print("Loading first 100,000 rows...")
ratings = pd.read_csv(os.path.join(dataset_path, "rating_complete.csv"), nrows=100000)
print(f"Sample shape: {ratings.shape}")
print(f"\nColumns: {ratings.columns.tolist()}")
print(f"\nFirst 5 records:")
print(ratings.head())
print(f"\nRating statistics:")
print(ratings.describe())
print(f"\nUnique users: {ratings['user_id'].nunique() if 'user_id' in ratings.columns else 'N/A'}")
print(f"Unique anime: {ratings['anime_id'].nunique() if 'anime_id' in ratings.columns else 'N/A'}")

# 4. Data distribution
print("\n" + "="*70)
print("4. KEY STATISTICS")
print("="*70)
print(f"Total anime titles: {len(anime):,}")
print(f"Anime with synopsis: {len(anime_synopsis):,}")
print(f"Sample ratings loaded: {len(ratings):,}")

if 'rating' in ratings.columns:
    print(f"\nRating distribution (sample):")
    print(ratings['rating'].value_counts().sort_index())

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print("✅ This dataset is PERFECT for a recommender system!")
print("✅ Contains: User IDs, Anime IDs, Ratings, Metadata, Synopses")
print("✅ Can build: Collaborative + Content-Based + Hybrid models")
print("="*70)
