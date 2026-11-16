import pandas as pd

# import data
df = pd.read_parquet(f'data/data_20261007.parquet')

# liste med år
years = df['dato'].dt.year.unique().tolist()
years.sort()

finalTestYear = 2025  # holdes eksklusivt til sidste test
incompleteYear = 2026 # Undlades at bruges

# Fjern rækkerne fra 2025 og 2026 fra selve data
df = df[df['dato'].dt.year < finalTestYear]



valYears = [2022, 2023, 2024]   # år der bruges som valideringsår
cutoffs = [1, 4, 7]             # sidste kendte måned ved hvert prognosetidspunkt

for år in valYears:
    for cutoff in cutoffs:
        print(år, cutoff)

