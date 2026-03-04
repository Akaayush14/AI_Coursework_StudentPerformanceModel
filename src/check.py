import pandas as pd

# Load your dataset
df = pd.read_csv('data/StudentPerformanceFactors.csv')  # Your actual filename with path

# Check initial structure
print("=" * 50)
print("DATASET INFO:")
print("=" * 50)
df.info()

print("\n" + "=" * 50)
print("FIRST 5 ROWS:")
print("=" * 50)
print(df.head())

print("\n" + "=" * 50)
print("DATASET SHAPE:")
print("=" * 50)
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")