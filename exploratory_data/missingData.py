import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_parquet(r'data/data_2026_09_25.parquet')

#pd.set_option("display.max_columns",50)

df = df.rename(columns={
    'Område':'område',
    'År':'år',
    'Kvartal':'kvartal',
    'Måned':'måned',
    'ATC kode':'atc_kode',
    'ATC tekst':'atc_tekst',
    'Produktnavn':'produktnavn',
    'Indbyggere d. 1. januar i opgørelsesåret':'indbyggere',
    'Omsætning, kr.':'omsætning',
    'Regionale udgifter til medicintilskud, kr.':'tilskud',
    'Regionale udgifter til medicintilskud, kr. pr. indbygger':'tilskud_per_indb',
    'Egenbetaling, kr.':'egenbetaling',
    'Mængdesalg':'mængdesalg',
    'Mængdesalgsenhed':'mængdesalgsenhed',
    'Mængdesalgsenhed pr. indbygger':'mængdesalgsenhed_per_indb',
    '*Regional tilskudsprocent, pct.' : 'tilskudsprocent',
    'Pris, kr. pr. solgt enhed':'pris_per_enhed'
    })

df['dato'] = pd.to_datetime({
    'year':df['år'],
    'month':df['måned'],
    'day': 1
})

df.head()
df.info()



mangler_tilskud = df[df['tilskud'].isna()]
mangler_tilskud['produktnavn'].value_counts()
mangler_tilskud[['omsætning', 'egenbetaling']].sum()

mangler_mængdesalg = df[df['mængdesalg'].isna()]
mangler_mængdesalg['produktnavn'].value_counts()
mangler_mængdesalg[['omsætning', 'tilskud', 'egenbetaling']].sum()

mangler_mængdesalgsenhed = df[df['mængdesalgsenhed'].isna()]
mangler_mængdesalgsenhed['produktnavn'].value_counts()
mangler_mængdesalgsenhed[['omsætning', 'tilskud', 'egenbetaling']].sum()

mangler_tilskudsprocent = df[df['tilskudsprocent'].isna()]
mangler_tilskudsprocent['produktnavn'].value_counts()
mangler_tilskudsprocent[['omsætning', 'tilskud', 'egenbetaling']].sum()

mangler_pris_per_enhed = df[df['pris_per_enhed'].isna()]
mangler_pris_per_enhed['produktnavn'].value_counts()
mangler_pris_per_enhed[['omsætning', 'tilskud', 'egenbetaling']].sum()


rå = df.copy()
print('Antal observationer:', len(rå))                                      # 817.624
print('antal dubletter:', rå.duplicated().sum())                            # 0
print('negativ omsætning:', (rå['omsætning'] < 0).sum())                    # 861

tabelvar = list(df.columns)
na = rå[list(tabelvar)].isna()
mangler = pd.DataFrame({
    'Mangler': na.sum(),
    'Mangler (%)': na.mean() * 100,
})
print(mangler.round(2).sort_values(['Mangler (%)', 'Mangler'], ascending=False))

berørt = na.any(axis=1)
oms = rå['omsætning'].abs()                                                 # absolutte beløb, da returneringer giver negative værdier
print('Observationer med mindst én manglende værdi:', berørt.sum())         # 1.934
print(f"  andel af omsætningen (absolutte beløb): "
      f"{oms[berørt].sum() / oms.sum() * 100:.4f} pct.")                    # under 0,01

# Tilskud
na_tilskud = na['tilskud']
forskel = (rå['egenbetaling'] - rå['omsætning'])[na_tilskud].abs()
print('Uden tilskud:', na_tilskud.sum())                                      # 33
print('  heraf egenbetaling = omsætning:', (forskel == 0).sum(),              # 33 ("præcis")
      '| største afvigelse:', forskel.max())

# Tilskudsprocent
na_pct = na['tilskudsprocent']
oms0 = rå['omsætning'] == 0
print('Uden tilskudsprocent:', na_pct.sum())                                  # 1.231
print('Omsætning er 0:', (na_pct & oms0).sum())                               # 1.198

# Mængdesalg og mængdeenhed
na_mængde = na['mængdesalg']
na_enhed = na['mængdesalgsenhed']
print('Uden mængdesalg:', na_mængde.sum(),                                    # 577
      'Antal produkter:', rå.loc[na_mængde, 'produktnavn'].nunique())         # 14

print(rå.loc[na_mængde, 'produktnavn'].value_counts())
print('uden mængdeenhed:', (na_mængde & na_enhed).sum())                        # 550

# Pris pr. enhed
na_pris = na['pris_per_enhed']
mængde0 = rå['mængdesalg'] == 0
print('Uden pris pr. enhed:', na_pris.sum())                                  # 1.889
print('mængdesalg mangler:', (na_pris & na_mængde).sum())                   # 577
print('mængdesalg = 0:', (na_pris & mængde0).sum())                         # 1.312
print('uforklaret:', (na_pris & ~na_mængde & ~mængde0).sum())               # 0