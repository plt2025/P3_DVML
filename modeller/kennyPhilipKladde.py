import pandas as pd


df = pd.read_parquet(f'data/data_20261007.parquet', columns=['område', 'atc_kode', 'dato', 'tilskud'])

df['year'] = df['dato'].dt.year
df['kvartal'] = df['dato'].dt.quarter

df = df.sort_values(
    by=['område', 'atc_kode', 'dato'], 
    ascending=[True, True, False]
)



df.groupby(['område', 'atc_kode', 'dato'])['tilskud'].sum()


df['tilskud_lag_1'] = df['tilskud'].shift(12)



df.head(200)



TARGIT = df['tilskud']
FEATURES = df[['område', 'atc_kode', 'dato']]
FEATURES.set_index('dato').sort_index(ascending=True)