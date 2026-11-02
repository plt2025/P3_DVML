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
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.expand_frame_repr', False)
print("Antal rækker efter aggregering:", len(df)) # 265407 rækker 

# lav 0-datapunkter ved manglende rækker ved eksisterende kombinationer af område og atc_kode
df = (
    df.set_index('dato') # gør dato til index, da resample() kræver et datetime-index
      .groupby(['atc_kode', 'område'])['tilskud'] # skaber grupper inden for atc_kode og område
      .resample('ME') # definerer den ønskede tidsfrekvens (månedlig med månedens sidste dag).
      .asfreq() # tilpasser tidsrækken til frekvensen og indsætter de manglende datoer mellem første og sidste observation for hver gruppe med NaN som tilskud
      .fillna(0) # erstatter alle NaN i tilskud med 0
      .reset_index() # nulstiller index, så 'dato' ikke bruges som index længere
)

# konstruerer lagvariable inden for hver ATC-kode og område.
df['tilskud_lag_1'] = df.groupby(['atc_kode', 'område'])['tilskud'].shift(1)
df['tilskud_lag_2'] = df.groupby(['atc_kode', 'område'])['tilskud'].shift(2)

print("Antal rækker efter tilføjelse af 0-datapunkter:", len(df)) # 300136 rækker
print(df.tail(10))





# ============ OPSÆTNING AF MODEL
TARGIT = df['tilskud']
FEATURES = df[['område', 'atc_kode', 'dato']]
FEATURES.set_index('dato').sort_index(ascending=True)
