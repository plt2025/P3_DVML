import pandas as pd
from datetime import date
import numpy as np

# ============== Formatkonvertering og cleaning =============== #
# ============================================================= #
dato = date.today().strftime('%Y%m%d')     # 'yyyymmdd'

# Læs Excel-filen
df = pd.read_excel("data/medicintilskud-juni-2026-udgivet-08092026.xlsx", sheet_name="Tabel 3B - Produktnavn, Region", header=6, usecols="B:R")

# Size tjek
df.info()                                           # 817.624 rækker / 17 kolonner
pd.set_option("display.max_columns", 20)

# Forkortelse af feature-navne
df = df.rename(columns={
    'ATC kode':'atc_kode',
    'ATC tekst':'atc_tekst',
    'Indbyggere d. 1. januar i opgørelsesåret':'indbyggere',
    'Omsætning, kr.':'omsætning',
    'Regionale udgifter til medicintilskud, kr.':'tilskud',
    'Regionale udgifter til medicintilskud, kr. pr. indbygger':'tilskud_per_indb',
    'Egenbetaling, kr.':'egenbetaling',
    'Mængdesalgsenhed pr. indbygger':'mængdesalgsenhed_per_indb',
    '*Regional tilskudsprocent, pct.' : 'tilskudsprocent',
    'Pris, kr. pr. solgt enhed':'pris_per_enhed'
    })

# Alle kolonne navne med små bogstaver
df.columns = df.columns.str.lower()

# Ny feature med dato
df['dato'] = pd.to_datetime({
    'year':df['år'],
    'month':df['måned'],
    'day': 1
})+ pd.offsets.MonthEnd(0)

# ============== Overblik =============== #
# ============================================================= #
tid      = ['år', 'kvartal', 'måned', 'dato']
geo      = ['område', 'indbyggere']
produkt  = ['atc_kode', 'atc_tekst', 'produktnavn', 'mængdesalgsenhed']
beløb    = ['omsætning', 'tilskud', 'egenbetaling']
mængde   = ['mængdesalg']
afledte = ['tilskudsprocent', 'pris_per_enhed','tilskud_per_indb', 'mængdesalgsenhed_per_indb']

overblik = df[beløb + mængde + afledte].describe(percentiles=[0.001, 0.01, 0.99, 0.999])
print(overblik.to_string(float_format='{:.2f}'.format))


år_tabel = df.groupby('år')[['omsætning', 'tilskud', 'egenbetaling']].sum() 
år_tabel['måneder'] = df.groupby('år')['måned'].nunique()
år_tabel.loc['I alt'] = år_tabel.sum()

år_tabel['diff/ kommunal tilskud'] = år_tabel['omsætning'] - år_tabel['tilskud'] - år_tabel['egenbetaling']
år_tabel['måneder'] = år_tabel['måneder'].astype(int)

print(år_tabel.to_string(float_format='{:,.1f}'.format))


# ============== Outlier =============== #
# ============================================================= #
oms = df['omsætning'].abs()                 # absolutte beløb, da returneringer giver negative værdier
oms0 = df['omsætning'] == 0
mængde0 = df['mængdesalg'] == 0

# Der ses outlier i tilskudspct dom burde være mellem 0-100 %.
# En brøk kan ikke opgøres, når nævneren er 0, eller værdien ligger uden for et meningsfuldt interval
tp = df['tilskudsprocent']
pris = df['pris_per_enhed']
ugyldig_tp = tp.notna() & (oms0 | ~tp.between(0, 100))
ugyldig_pris = pris.notna() & (mængde0 | (pris < 0))

print('Ugyldig tilskudsprocent (omsætning = 0 eller uden for 0-100):', ugyldig_tp.sum())
print('Ugyldig pris pr. enhed (mængdesalg = 0 eller negativ):', ugyldig_pris.sum())
print(tp[ugyldig_tp].sort_values().to_string(float_format='{:.0f}'.format))
andel = oms[ugyldig_tp].sum() / oms.sum() * 100
print(f'Andel af omsætningen: {andel:.3f} pct.')


# ============== Missing data =============== #
# ============================================================= #
tabelvar = list(df.columns)
tabelvarNum = beløb + mængde + afledte

# Dubletter
print('antal dubletter:', df.duplicated().sum())                            # 0

# Manglende værdier
na = df[list(tabelvar)].isna()
berørt = na.any(axis=1)

mangler = pd.DataFrame({
    'Mangler': na.sum(),
    'Mangler (%)': na.mean() * 100,
})
print(mangler.round(2).sort_values(['Mangler (%)', 'Mangler'], ascending=False))


print('Observationer med mindst én manglende værdi:', berørt.sum())         # 1.934
print(f"  andel af omsætningen (absolutte beløb): "
      f"{oms[berørt].sum() / oms.sum() * 100:.4f} pct.")                    # under 0,01

# Negative værdier (kun beløb og mængde)
neg = df[beløb + mængde] < 0
negative = pd.DataFrame({
    'Negative': neg.sum(),
    'Negative (%)': neg.mean() * 100,
    'Sum af negative': df[beløb + mængde].where(neg).sum(),   # summerer kun de negative værdier
}).sort_values(['Negative (%)', 'Negative'], ascending=False)
print(negative.to_string(float_format='{:.2f}'.format))

# Tilskud
na_tilskud = na['tilskud']
reelt0 = na_tilskud & (df['egenbetaling'] == df['omsætning'])
print('Uden tilskud:', na_tilskud.sum())                                      # 33
print('  heraf egenbetaling = omsætning:', reelt0.sum())                      # 33 ("præcis")

# Tilskudsprocent
na_pct = na['tilskudsprocent']
print('Uden tilskudsprocent:', na_pct.sum())                                  # 1.231
print('Omsætning er 0:', (na_pct & oms0).sum())                               # 1.198
print('Resten er rækkerne uden tilskud:', (na_pct & ~oms0).equals(na_tilskud))   # True

# Mængdesalg og mængdeenhed
na_mængde = na['mængdesalg']
na_enhed = na['mængdesalgsenhed']
print('Uden mængdesalg:', na_mængde.sum(),                                    # 577
      'Antal produkter:', df.loc[na_mængde, 'produktnavn'].nunique())         # 14

print(df.loc[na_mængde, 'produktnavn'].value_counts())
print('uden mængdeenhed:', (na_mængde & na_enhed).sum())                        # 550

# Pris pr. enhed
na_pris = na['pris_per_enhed']
print('Uden pris pr. enhed:', na_pris.sum())                                  # 1.889
print('mængdesalg mangler:', (na_pris & na_mængde).sum())                   # 577
print('mængdesalg = 0:', (na_pris & mængde0).sum())                         # 1.312

# Rensning: ugyldige brøker sættes til manglende (beløbene bevares)
df.loc[ugyldig_pris, 'pris_per_enhed'] = np.nan
df.loc[ugyldig_tp, 'tilskudsprocent'] = np.nan

# Rensning: manglende tilskud, hvor egenbetaling = omsætning, er reelt 0 (intet tilskud udbetalt)
df.loc[reelt0, ['tilskud', 'tilskud_per_indb', 'tilskudsprocent']] = 0

# gør df klar til merge med df_forbrugere
df = df.rename(columns={'atc_kode': 'atc5'})
df['periode'] = df['dato'].dt.to_period('M')

# Merge med df_forbrugere.
df_forbrugere = pd.read_parquet("data/df_brugere.parquet")
df = df.merge(
    df_forbrugere,
    on=['atc5', 'område', 'periode'],
    how='left'
)

# clean 'brugere' kolonnen, da negative værdier skal ændres
neg = df['brugere'] < 0
print(neg.sum()) # 43453 værdier med -1 i 'brugere' kolonnen
print(sorted(df.loc[neg, 'brugere'].unique())) # -1 som eneste negativ værdi i 'brugere' kolonnen
df['brugere'] = df['brugere'].replace(-1, 2) # ændrer -1 til 2 i 'brugere' kolonnen

# ============== GEM SOM PARQUET =============== #
# ============================================================= #
# Gem som Parquet
#df.to_parquet(f'data/data_{dato}.parquet', compression='zstd', compression_level=10)





# ============== ATC3-AGGREGERING =============== #
# ===================================================================== #


# ATC3 = de første 4 tegn i ATC-koden (fx A10BA02 -> A10B)
df['atc3'] = df['atc5'].str[:4]

 
# ---------- Tabel 1: Sammenhængende tidsserier for beløb ---------- 
# Aggregering. dropna=False sikrer, at rækker uden ATC-kode ikke forsvinder.

df_atc3 = df.groupby(['område', 'atc3', 'dato'], as_index=False)[beløb].sum()

# Fyld manglende måneder ud pr. (område, atc3) med 0-datapunkter
df_atc3 = (
    df_atc3.set_index('dato')
      .groupby(['område', 'atc3'])[beløb] # grupper på område + atc3, vælg kun beløbskolonnerne
      .resample('ME') # Definerer den månedlige tidsakse (månedens sidste dag) pr. gruppe
      .asfreq() # indsætter manglende rækker mellem første og sidste observation for hver gruppe med NaN i beløbskolonnerne
      .reset_index() # område, atc3, dato bliver kolonner igen
)

df_atc3[beløb] = df_atc3[beløb].fillna(0) # NaN i omsætning, tilskud og egenbetaling sættes lig 0.

# Genberegn tidskolonner afledt af dato, da groupby droppede dem ved udfyldning 0-datapunkter
df_atc3['år'] = df_atc3['dato'].dt.year
df_atc3['periode'] = df_atc3['dato'].dt.to_period('M')

# Indb df med ét indbyggertal pr. område og år, max() vælger det højeste indbyggertal i året for et område
indb = df.groupby(['område', 'år'], as_index=False)['indbyggere'].max()

# Tilføj indbyggere fra indb til df_atc3 ved at matche på område og år. Rækker i df_atc3 bevares (how='left'), rækker uden match får NaN.
df_atc3 = df_atc3.merge(indb, on=['område', 'år'], how='left', validate='many_to_one')

# Afledt værdi: kræver både tilskud og indbyggere, så den beregnes efter merge
df_atc3['tilskud_per_indb'] = df_atc3['tilskud'] / df_atc3['indbyggere']

# ---------- Tabel 2: Mængdesalg pr. mængdesalgsenhed ----------
# Mængder summeres kun inden for samme enhed. Ingen 0-udfyldning: pris pr. enhed beregnes i feature-scriptet som sum(tilskud) / sum(mængdesalg) over perioden, og manglende måneder tæller som 0.
# Rækker uden mængdesalg eller enhed udelades. Ellers gør groupby().sum() NaN til 0, og prisen bliver tilskud / 0 = inf. Deres beløb er stadig med i tabel 1.

har_mængde = df['mængdesalg'].notna() & df['mængdesalgsenhed'].notna()
df_mængde = (
    df[har_mængde]
      .groupby(['område', 'atc3', 'mængdesalgsenhed', 'dato'], as_index=False)
      [beløb + ['mængdesalg']].sum()
)
df_mængde['år'] = df_mængde['dato'].dt.year
df_mængde['periode'] = df_mængde['dato'].dt.to_period('M')
df_mængde = df_mængde.drop(columns='dato')

# ---------- Tilføj brugere (sum af ATC5-brugere pr. ATC3) ----------
df_brugere_atc3 = (
    df.groupby(['område', 'atc3', 'dato'], as_index=False)['brugere'].sum()
      .rename(columns={'brugere': 'brugere_sum'})
)
df_atc3 = df_atc3.merge(
    df_brugere_atc3,
    on=['område', 'atc3', 'dato'],
    how='left',
    validate='one_to_one'
)
df_atc3['brugere_sum'] = df_atc3['brugere_sum'].fillna(0)


# ============== GEM SOM PARQUET =============== #
df_atc3.to_parquet(f'data/data_atc3_{dato}.parquet', compression='zstd', compression_level=10)
df_mængde.to_parquet(f'data/data_atc3_maengde_{dato}.parquet', compression='zstd', compression_level=10)
