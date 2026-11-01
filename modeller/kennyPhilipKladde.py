import pandas as pd

# ========== LOADING DATA ============
df = pd.read_parquet(f'data/data_20261007.parquet', columns=['område', 'atc_kode', 'produktnavn', 'dato', 'tilskud'])

# ========== SIKRE DATATYPE PÅ EKSISTERDE FEATURES ============
df['year'] = df['dato'].dt.year
df['kvartal'] = df['dato'].dt.quarter

# ========== OPSÆTNING FORUD LAG-FEATURES ============
df = df.sort_values(
    by=['område', 'atc_kode', 'produktnavn', 'dato'], 
    ascending=[True, True, True, False]
)


# ========== KENNY LAG FEATURES

# aggregerer produkternes tilskud på ATC-kode, område og dato.
df = df.groupby(['atc_kode', 'område', 'dato'], as_index=False)['tilskud'].sum()
# konstruerer lagvariable inden for hver ATC-kode og område.
df['tilskud_lag_1'] = df.groupby(['atc_kode', 'område'])['tilskud'].shift(1)
df['tilskud_lag_2'] = df.groupby(['atc_kode', 'område'])['tilskud'].shift(2)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.expand_frame_repr', False)

print(df.head(100))





# ============ OPSÆTNING AF MODEL
TARGIT = df['tilskud']
FEATURES = df[['område', 'atc_kode', 'dato']]
FEATURES.set_index('dato').sort_index(ascending=True)
