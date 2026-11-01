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




df['tilskud_lag_1'] = df['tilskud'].shift(12)




# ============ OPSÆTNING AF MODEL
TARGIT = df['tilskud']
FEATURES = df[['område', 'atc_kode', 'dato']]
FEATURES.set_index('dato').sort_index(ascending=True)