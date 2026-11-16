import pandas as pd

# import data
df = pd.read_parquet(f'data/data_20261007.parquet')

df['periode'] = df['dato'].dt.to_period('M')   # måned uden dag, burde nok være i dataklargøring...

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

        nord_skjult = skjult[skjult['område'] == 'Region Nordjylland']
        faktisk_rest = nord_skjult['tilskud'].sum()

        y_val = nord_skjult.groupby('atc_kode')['tilskud'].sum()
        y_val_alle[(år, cutoff)] = y_val

        print(år, cutoff, 
              '| KENDT:', kendt['periode'].min(), 'til', kendt['periode'].max(),
              '| SKJULT:', skjult['periode'].min(), 'til', skjult['periode'].max())
