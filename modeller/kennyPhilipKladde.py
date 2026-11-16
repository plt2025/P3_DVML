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

# ========== KENNY UNDERSØGELSE AF ANTAL BRUDTE SERIER & MANGLENDE MÅNEDER PÅ ATC1-5
def check_missing_months(group):
    # Laver en pandas Series (en enkelt kolonne) som indeholder sorteret 'dato' fra df.
    dates = group['dato'].sort_values()

    # Opretter en månedlig PeriodIndex (samling af tidsperioder) for hver gruppe af ATC og region med alle måneder fra start- til slutmåned.
    expected = pd.period_range(
        start=dates.min(),
        end=dates.max(),
        freq='M'
    )

    # Konverterer datoerne til månedlig PeriodIndex (samling af tidsperioder). unique() fjerne dubletter
    actual = dates.dt.to_period('M').unique()

    # Sammenligner månederne i expected og actual. len() viser antallet af måneder der mangler i actual.
    missing = len(expected.difference(actual))

    # returnerer en pandas series med antal manglende måneder, brudte serier og antal måneder
    return pd.Series({
        'antal_måneder': len(expected),
        'manglende_måneder': missing,
        'brudt_serie': missing > 0
    })


# Undersøg ATC1, ATC2, ATC3, ATC4 og ATC5
for niveau, antal_tegn in enumerate([1, 3, 4, 5, 7], start=1):

    # Opretter en kolonne for hvert ATC-niveau.
    # .str[:antal_tegn] er slicing, som udvælger de første antal_tegn tegn fra ATC-koden.
    df[f'ATC{niveau}'] = df['atc_kode'].str[:antal_tegn]

    # Undersøg hver kombination af ATC-kode og område
    resultat = (
        df.groupby([f'ATC{niveau}', 'område'])
          .apply(check_missing_months, include_groups = False)
          .reset_index()
    )

    antal_serier = len(resultat)
    antal_brudte = resultat['brudt_serie'].sum() # Tager summen af antallet af true værdier i pandas Serien.
    antal_komplette = antal_serier - antal_brudte

    print(f"\n===== ATC{niveau} =====")
    print("Antal serier:", antal_serier)
    print("Antal brudte serier:", antal_brudte)
    print("Antal komplette serier:", antal_komplette)
    print("Antal måneder i alt:", resultat['antal_måneder'].sum())
    print("Antal manglende måneder:", resultat['manglende_måneder'].sum())
    print("Andel brudte serier:", round(antal_brudte / antal_serier * 100, 2), "%")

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
