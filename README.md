# Anime Recommender System

A hybrid recommendation system that predicts anime ratings using collaborative filtering and content-based approaches. Built with SVD matrix factorization and TF-IDF similarity matching.

## Dataset

From Kaggle's Anime Recommendation Database 2020:
- 17,562 anime titles with metadata
- 16,214 anime with synopsis
- Millions of user ratings (1-10 scale)
- Features: genres, type, episodes, producers, studios

## Installation
```bash
pip install -r requirements.txt
```

Dataset auto-downloads on first run (~660MB)

## Usage

Train all models:
```bash
python train.py
```

Get recommendations:
```bash
python inference.py --mode user --user_id 123 --top_n 10
```

Find similar anime:
```bash
python inference.py --mode similar --anime "Cowboy Bebop" --top_n 10
```

## Project Structure

```
src/
├── config.py              # Config and hyperparameters
├── data_loader.py         # Data loading utilities  
├── preprocessing.py       # Data preprocessing
├── collaborative.py       # Collaborative filtering (SVD)
├── content_based.py       # Content-based filtering (TF-IDF)
├── hybrid.py              # Hybrid model
└── evaluation.py          # Evaluation metrics

train.py                   # Training pipeline
inference.py               # Generate recommendations
```

## Approach

**Collaborative Filtering:** SVD matrix factorization to learn user preferences from ratings

**Content-Based:** TF-IDF on genres + synopsis, cosine similarity for recommendations

**Hybrid:** Weighted combination (60% collaborative, 40% content-based)

Metrics: RMSE, MAE, Precision@K, Recall@K
│   ├── content_based.py          # Content-based filtering (TF-IDF)
│   ├── hybrid.py                 # Hybrid model
│   └── evaluation.py             # Evaluation metrics
│
├── notebooks/                    # Analysis notebook
│   └── 01_exploratory_data_analysis.ipynb
│
├── train.py                      # Training pipeline
├── inference.py                  # Generate recommendations
└── requirements.txt              # Dependencies

## Results

Expected performance metrics:

| Model | RMSE | MAE |
|-------|------|-----|
| Collaborative Filtering | 0.85-0.95 | 0.65-0.75 |
| Content-Based | 1.0-1.2 | 0.80-0.95 |
| Hybrid | 0.80-0.90 | 0.60-0.70 |