import pandas as pd

# import data
df = pd.read_parquet(f'data/data_20261007.parquet')

# liste med år
years = df['dato'].dt.year.unique().tolist()
years.sort()

finalTestYear = 2025  # holdes eksklusivt til sidste test
incompleteYear = 2026 # Undlades at bruges

# År der indgår i træningen
trainYears = years.copy()
trainYears.remove(finalTestYear)
trainYears.remove(incompleteYear)



df[df["dato"].dt.year.isin(trainYears)]