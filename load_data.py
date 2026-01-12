# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd

# Set the path to the file you'd like to load
file_path = ""

print("Loading Anime Recommendation Database 2020...")
print("This dataset typically contains multiple CSV files.\n")

# Load the dataset
try:
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "hernan4444/anime-recommendation-database-2020",
        file_path,
    )
    
    print("First 5 records:")
    print(df.head())
    
    # Display basic dataset information
    print("\n" + "="*50)
    print("DATASET OVERVIEW")
    print("="*50)
    print(f"\nDataset shape: {df.shape}")
    print(f"Number of rows: {df.shape[0]:,}")
    print(f"Number of columns: {df.shape[1]}")
    
    print("\n" + "="*50)
    print("COLUMN NAMES")
    print("="*50)
    print(df.columns.tolist())
    
    print("\n" + "="*50)
    print("DATA TYPES & MISSING VALUES")
    print("="*50)
    print(df.info())
    
    print("\n" + "="*50)
    print("BASIC STATISTICS")
    print("="*50)
    print(df.describe())
    
    print("\n" + "="*50)
    print("MISSING VALUES COUNT")
    print("="*50)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values found!")
        
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("\nNote: This dataset may contain multiple files.")
    print("You may need to specify the file_path parameter.")
