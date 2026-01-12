import kagglehub
import os

print("Downloading anime dataset...")
# Download dataset
path = kagglehub.dataset_download("hernan4444/anime-recommendation-database-2020")

print(f"\nDataset downloaded to: {path}")
print("\nAvailable files:")
print("="*60)

# List all files in the dataset
for root, dirs, files in os.walk(path):
    for file in files:
        file_path = os.path.join(root, file)
        file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
        print(f"  • {file} ({file_size:.2f} MB)")
