import pandas as pd
from pathlib import Path
from analyse_faelles_pris_og_maengde import pris_og_mængde_pr_serie

# ==================================================
# ANALYSE TRIN 4: MÆNGDEVÆKST
# Rapport: afsnit Trin 4 (sec:md-trin4)
# Spørgsmål:
#   1. Hvorfor afprøve mængdevækst?
#      A. Fortsætter mængden i samme retning resten af året?
#      B. Hænger mængdevæksten sammen med fejlen fra trin 3?
#      C. Hvor meget ændrer pris og mængde sig typisk?
#      D. Andre kandidater (til dokumentation, ikke i rapporten)
#   2. Bliver modellen bedre?                                     -> tab:md-trin4
#   3. Hvor kommer gevinsten fra den nationale mængdevækst?
#   4. Hvorfor hjælper den regionale mængdevækst ikke? (A10B januar 2024)
# Læser: resultater/run31, run33, run42, run43 (.xlsx) og data/data_20261007.parquet
# Gemmer: resultater/analyse_trin4_maengdevaekst.xlsx
# Kræver analyse_faelles_pris_og_maengde.py i samme mappe. Der trænes ingen modeller her.
# ==================================================

# Find projektmappen P3_DVML (scriptet ligger i undermappen Analyse)
try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:
    project_root = Path.cwd()

RESULTATER = project_root / 'resultater'
PRODUKTDATA = project_root / 'data' / 'data_20261007.parquet'
TABELFIL = RESULTATER / 'analyse_trin4_maengdevaekst.xlsx'

# Kørsler. Navn i tabellerne -> filnavn i resultater/ (uden .xlsx). Alle med vækst-target, vægt og prisindeks
KØRSLER = {
    'Trin 3': 'run31',
    '+ mængdevækst_i_år': 'run33',
    '+ mængdevækst_3m': 'run43',
    '+ mængdevækst_3m_national': 'run42',
}
TRIN_3 = 'Trin 3'
NATIONAL = '+ mængdevækst_3m_national'
REGIONAL = '+ mængdevækst_3m'
VAL_REGION = 'Region Nordjylland'
EKSEMPEL_ATC3 = 'A10B'
MIN_STØRRELSE = 1_000_000       # Spørgsmål 1: kun serier over 1 mio. kr. forrige år
MÅNEDER = [1, 4, 7]
FOLD_NØGLE = ['område', 'år', 'måned']
NØGLE = ['område', 'atc3', 'år', 'måned']


def læs_kørsel(fil):
    """Alle ark i én resultatfil fra hovedscriptet. Ordbog: arkets navn -> tabel."""
    return pd.read_excel(RESULTATER / f'{fil}.xlsx', sheet_name=None)


def årstotal_fejl(prognose, faktisk, serier):
    """Læg seriernes prognoser sammen til årstotaler. Absolut fejl pr. region og fold (mio. kr.)."""
    fejl = (prognose - faktisk).groupby([serier['område'], serier['år'], serier['måned']]).sum()
    return fejl.abs() / 1e6


kørsler = {navn: læs_kørsel(fil) for navn, fil in KØRSLER.items()}


# ==================================================
# SPØRGSMÅL 1: HVORFOR AFPRØVE MÆNGDEVÆKST?
# ==================================================
# Serier over 1 mio. kr. i alle regioner og folds med trin 3's prognoser og pris og mængde fra produktdata
pris_mængde = pris_og_mængde_pr_serie(PRODUKTDATA)
D = kørsler[TRIN_3]['Pr gruppe']
D = D[(D['rest_sidste_år'] > MIN_STØRRELSE) & (D['prognose_rest'] > 0) & (D['faktisk_rest'] > 0)]
D = D[NØGLE + ['rest_sidste_år', 'prognose_rest', 'faktisk_rest']].merge(pris_mængde, on=NØGLE, how='left')
D['faktisk_over_forudsagt'] = D['faktisk_rest'] / D['prognose_rest']       # over 1: prognosen var for lav
D['vækst'] = D['faktisk_rest'] / D['rest_sidste_år']
D['mængde_del'] = D['orakel_mængde_rest']                                    # mængden i resten af året
D['pris_del'] = D['vækst'] / D['mængde_del']                                 # resten af væksten er prisen

# A: Fortsætter mængden i samme retning? Kun rækker, hvor mængden faktisk ændrede sig før og efter
rækker = []
for kendt in ['mængdevækst_i_år', 'mængdevækst_3m', 'mængdevækst_3m_national']:
    ok = D[kendt].notna() & D['mængde_del'].notna() & (D[kendt] != 1) & (D['mængde_del'] != 1)
    steg_før = D.loc[ok, kendt] > 1
    steg_efter = D.loc[ok, 'mængde_del'] > 1
    rækker.append({'Kendt ved afskæringen': kendt,
                   'Samme retning resten af året (%)': (steg_før == steg_efter).mean() * 100,
                   'Steg før og steg også efter (%)': steg_efter[steg_før].mean() * 100})
tabel_1a = pd.DataFrame(rækker)
print('\nSpørgsmål 1A: Fortsætter mængden i samme retning efter afskæringen?')
print(tabel_1a.round(1).to_string(index=False))

# B: Fem lige store grupper efter mængdevækst_i_år. Median af faktisk/forudsagt i trin 3
gruppe = pd.qcut(D['mængdevækst_i_år'], 5, labels=False) + 1
tabel_1b = D.groupby(gruppe).agg(Serier=('mængdevækst_i_år', 'size'),
                                 Mængdevækst_fra=('mængdevækst_i_år', 'min'),
                                 Mængdevækst_til=('mængdevækst_i_år', 'max'),
                                 Faktisk_over_forudsagt=('faktisk_over_forudsagt', 'median'))
tabel_1b.index.name = 'Femtedel'
print('\nSpørgsmål 1B: Mængdevækst frem til afskæringen og fejlen fra trin 3 (median af faktisk/forudsagt)')
print(tabel_1b.round(3).to_string())

# C: Typisk ændring fra forrige år (median af den absolutte ændring)
tabel_1c = pd.DataFrame({'Typisk prisændring (%)': [(D['pris_del'] - 1).abs().median() * 100],
                         'Typisk mængdeændring (%)': [(D['mængde_del'] - 1).abs().median() * 100]})
print('\nSpørgsmål 1C: Hvor meget ændrer pris og mængde sig typisk fra forrige år?')
print(tabel_1c.round(1).to_string(index=False))

# D: Andre kandidater. Rangkorrelation med faktisk/forudsagt i trin 3 (til dokumentation)
kandidater = ['mængdevækst_i_år', 'mængdevækst_3m', 'mængdevækst_3m_national', 'pristrend_3m',
              'prisindeks_national', 'pristrend_3m_national', 'tilskudsandel_ændring', 'vækst_i_år',
              'antal_produkter_ændring', 'restandel_forrige_år', 'vækst_forrige_år']
tabel_1d = pd.DataFrame({'Rangkorrelation med faktisk/forudsagt': {
    k: D[k].corr(D['faktisk_over_forudsagt'], method='spearman') for k in kandidater}})
print('\nSpørgsmål 1D: Kandidater kendt ved afskæringen og fejlen fra trin 3')
print(tabel_1d.round(2).to_string())


# ==================================================
# SPØRGSMÅL 2: BLIVER MODELLEN BEDRE?
# ==================================================
basis = kørsler[TRIN_3]['Pr fold og region'].set_index(FOLD_NØGLE)['fejl_mio'].abs()
rækker = {}
for navn, ark in kørsler.items():
    folds = ark['Pr fold og region']
    fejl = folds.set_index(FOLD_NØGLE)['fejl_mio'].abs()
    nord = fejl.xs(VAL_REGION, level='område')
    rækker[navn] = {**{f'NJ m{m}': nord.xs(m, level='måned').mean() for m in MÅNEDER},
                    'NJ gns.': nord.mean(),
                    'Alle regioner gns.': fejl.mean(),
                    'Slår trin 3 (af 45)': (fejl < basis).sum()}
naiv = folds.set_index(FOLD_NØGLE)['fejl_naiv_mio'].abs()
naiv_nord = naiv.xs(VAL_REGION, level='område')
rækker['Naiv'] = {**{f'NJ m{m}': naiv_nord.xs(m, level='måned').mean() for m in MÅNEDER},
                  'NJ gns.': naiv_nord.mean(), 'Alle regioner gns.': naiv.mean()}
tabel_2 = pd.DataFrame(rækker).T
print('\nSpørgsmål 2: MAE på årstotalen (mio. kr.) og antal af 45 regioner og folds, hvor kørslen slår trin 3')
print(tabel_2.round(1).to_string())


# ==================================================
# SPØRGSMÅL 3: HVOR KOMMER GEVINSTEN FRA DEN NATIONALE MÆNGDEVÆKST?
# ==================================================
# Den nationale variants prognoser for alle serier undtagen A10B, hvor trin 3's prognoser bruges.
# Forsvinder gevinsten, skyldes den A10B.
sammen = kørsler[TRIN_3]['Pr gruppe'][NØGLE + ['prognose_rest', 'faktisk_rest']].merge(
    kørsler[NATIONAL]['Pr gruppe'][NØGLE + ['prognose_rest']], on=NØGLE, suffixes=(' trin 3', ' national'))
er_eksempel = sammen['atc3'] == EKSEMPEL_ATC3
sammen['national, A10B fra trin 3'] = sammen['prognose_rest national'].where(~er_eksempel, sammen['prognose_rest trin 3'])
rækker = {}
for kolonne, navn in [('prognose_rest trin 3', 'Trin 3'), ('prognose_rest national', 'National'),
                      ('national, A10B fra trin 3', f'National, {EKSEMPEL_ATC3} fra trin 3')]:
    fejl = årstotal_fejl(sammen[kolonne], sammen['faktisk_rest'], sammen)
    rækker[navn] = {'NJ gns.': fejl.xs(VAL_REGION, level='område').mean(),
                    'Alle regioner gns.': fejl.mean(),
                    **{f'Alle regioner {år}': fejl.xs(år, level='år').mean() for år in [2022, 2023, 2024]}}
tabel_3 = pd.DataFrame(rækker).T
dårligere_2024 = (kørsler[NATIONAL]['Pr fold og region'].set_index(FOLD_NØGLE)['fejl_mio'].abs() > basis).xs(2024, level='år')
print(f'\nSpørgsmål 3: MAE (mio. kr.) med og uden gevinsten fra {EKSEMPEL_ATC3}')
print(tabel_3.round(1).to_string())
print(f'Regioner og folds i 2024, hvor den nationale variant er dårligere end trin 3: {dårligere_2024.sum()} af {len(dårligere_2024)}')


# ==================================================
# SPØRGSMÅL 4: A10B I JANUAR 2024 MED DEN REGIONALE MÆNGDEVÆKST
# ==================================================
regional = kørsler[TRIN_3]['Pr gruppe'][NØGLE + ['rest_sidste_år', 'prisindeks', 'prognose_rest', 'faktisk_rest']].merge(
    kørsler[REGIONAL]['Pr gruppe'][NØGLE + ['mængdevækst_3m', 'prognose_rest']], on=NØGLE, suffixes=(' trin 3', ' regional'))
a10b = regional[(regional['atc3'] == EKSEMPEL_ATC3) & (regional['år'] == 2024) & (regional['måned'] == 1)]
tabel_4 = pd.DataFrame({
    'Region': a10b['område'],
    'Prisindeks': a10b['prisindeks'],
    'Mængdevækst 3 mdr.': a10b['mængdevækst_3m'],
    'Forudsagt vækst trin 3': a10b['prognose_rest trin 3'] / a10b['rest_sidste_år'],
    'Forudsagt vækst regional': a10b['prognose_rest regional'] / a10b['rest_sidste_år'],
    'Faktisk vækst': a10b['faktisk_rest'] / a10b['rest_sidste_år'],
    'Fejl trin 3 (mio. kr.)': (a10b['prognose_rest trin 3'] - a10b['faktisk_rest']) / 1e6,
    'Fejl regional (mio. kr.)': (a10b['prognose_rest regional'] - a10b['faktisk_rest']) / 1e6,
})
print(f'\nSpørgsmål 4: {EKSEMPEL_ATC3}, januar 2024. Fejl = prognose minus faktisk')
print(tabel_4.round(2).to_string(index=False))
print(f'Samlet ændring i fejl for {EKSEMPEL_ATC3} (mio. kr.):',
      round(tabel_4['Fejl regional (mio. kr.)'].sum() - tabel_4['Fejl trin 3 (mio. kr.)'].sum(), 1))


# ==================================================
# GEM
# ==================================================
with pd.ExcelWriter(TABELFIL) as excel:
    tabel_1a.to_excel(excel, sheet_name='1A Samme retning', index=False)
    tabel_1b.to_excel(excel, sheet_name='1B Mængdevækst og fejl')
    tabel_1c.to_excel(excel, sheet_name='1C Typisk ændring', index=False)
    tabel_1d.to_excel(excel, sheet_name='1D Andre kandidater')
    tabel_2.to_excel(excel, sheet_name='2 MAE')
    tabel_3.to_excel(excel, sheet_name='3 Gevinst fra A10B')
    tabel_4.to_excel(excel, sheet_name='4 A10B januar 2024', index=False)
print('\nGemt:')
print('  Tabeller:', TABELFIL)
