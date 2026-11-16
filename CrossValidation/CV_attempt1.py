import pandas as pd

# import data
df = pd.read_parquet(f'data/data_atc3_20261116.parquet')

finalTestYear = 2025  # holdes eksklusivt til sidste test
incompleteYear = 2026 # Undlades at bruges

# Fjern rækkerne fra 2025 og 2026 fra selve data
df = df[df['dato'].dt.year < finalTestYear]

valYears = [2022, 2023, 2024]   # år der bruges som valideringsår
cutoffs = [1, 4, 7]             # sidste kendte måned ved hvert prognosetidspunkt

y_val_alle = {}

for år in valYears:
    for cutoff in cutoffs:
        grænse = pd.Period(year= år, month= cutoff, freq='M')
        kendt = df[df['periode'] <= grænse]
        skjult = df[( df['periode'] > grænse) & (df['periode'].dt.year == år)]

        y_val = skjult.groupby('atc3')['tilskud'].sum()
        y_val_alle[(år, cutoff)] = y_val

        print(år, cutoff, 
              '| KENDT:', kendt['periode'].min(), 'til', kendt['periode'].max(),
              '| SKJULT:', skjult['periode'].min(), 'til', skjult['periode'].max())
