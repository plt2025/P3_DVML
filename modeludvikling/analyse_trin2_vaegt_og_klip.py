import pandas as pd
from pathlib import Path

# ==================================================
# ANALYSE TRIN 2: VÆGT OG KLIP
# Rapport: afsnit Trin 2 (sec:md-trin2)
# Spørgsmål:
#   1. Gør vægt eller klip modellen bedre?                          -> tab:md-trin2
#   2. Hvor skæve er vægtene? (effektivt antal serier)
#   3. Hvor mange træningsrækker rammer klip, og hvor meget fylder de i tabet?
#   4. Ved modellen mere om væksten med vægt? (korrelation og A10B)
# Tabellen over tab pr. størrelse (tab:md-tab-stoerrelse) laves i analyse_trin1_vaekst_target.py.
# Læser: resultater/run13.xlsx, run21.xlsx, run20ny.xlsx og run22.xlsx
# Gemmer: resultater/analyse_trin2_vaegt_og_klip.xlsx
# Der trænes ingen modeller her.
# ==================================================

# Find projektmappen P3_DVML (scriptet ligger i undermappen Analyse)
try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:
    project_root = Path.cwd()

RESULTATER = project_root / 'resultater'
TABELFIL = RESULTATER / 'analyse_trin2_vaegt_og_klip.xlsx'

# Kørsler. Navn i tabellerne -> filnavn i resultater/ (uden .xlsx). Alle med vækst-target og kendt_i_år
KØRSLER = {
    'Trin 1': 'run13',
    'Klip': 'run21',
    'Vægt': 'run20(ny)',
    'Vægt og klip': 'run22',
}
VÆGT = 'Vægt'                   # Den valgte variant
KLIP = 10
VAL_REGION = 'Region Nordjylland'
EKSEMPEL_ATC3 = 'A10B'
MIN_STØRRELSE = 1_000_000       # Spørgsmål 4: kun serier over 1 mio. kr. forrige år


def læs_kørsel(fil):
    """Alle ark i én resultatfil fra hovedscriptet. Ordbog: arkets navn -> tabel."""
    return pd.read_excel(RESULTATER / f'{fil}.xlsx', sheet_name=None)


kørsler = {navn: læs_kørsel(fil) for navn, fil in KØRSLER.items()}


# ==================================================
# SPØRGSMÅL 1: MAE MED OG UDEN VÆGT OG KLIP
# ==================================================
rækker = {}
for navn, ark in kørsler.items():
    folds = ark['Pr fold og region']
    nord = folds[folds['område'] == VAL_REGION]
    række = {f'NJ m{m}': fejl.abs().mean() for m, fejl in nord.groupby('måned')['fejl_mio']}
    række['Alle regioner gns.'] = folds['fejl_mio'].abs().mean()
    rækker[navn] = række
række = {f'NJ m{m}': fejl.abs().mean() for m, fejl in nord.groupby('måned')['fejl_naiv_mio']}
række['Alle regioner gns.'] = folds['fejl_naiv_mio'].abs().mean()
rækker['Naiv'] = række
tabel_1 = pd.DataFrame(rækker).T
print('\nSpørgsmål 1: MAE (mio. kr.), Nordjylland pr. afskæringsmåned og gennemsnit for alle regioner')
print(tabel_1.round(1).to_string())


# ==================================================
# SPØRGSMÅL 2: EFFEKTIVT ANTAL SERIER
# ==================================================
# n_eff = (sum af vægte)^2 / sum af vægte^2: hvor mange lige store serier vægtene svarer til.
# Træningen er den samme for alle regioner i et fold, så Nordjyllands rækker bruges.
folds = kørsler[VÆGT]['Pr fold og region']
tabel_2 = (folds[folds['område'] == VAL_REGION][['år', 'måned', 'n_træning', 'n_eff']]
           .rename(columns={'år': 'Valideringsår', 'måned': 'Måned', 'n_træning': 'Træningsrækker',
                            'n_eff': 'Effektivt antal serier'}))
print('\nSpørgsmål 2: Træningsrækker og effektivt antal serier med vægt')
print(tabel_2.round(0).to_string(index=False))


# ==================================================
# SPØRGSMÅL 3: KLIP
# ==================================================
træning = kørsler[VÆGT]['Træning']
træning = træning[træning['med_i_træning']].copy()
træning['vækst'] = træning['rest_året'] / træning['rest_sidste_år']

# A: Hver træningsrække tælles én gang, selvom den indgår i flere folds
unikke = træning.drop_duplicates(['område', 'atc3', 'år', 'måned'])
over_klip = unikke[unikke['vækst'] > KLIP]

# B: Hvor meget fylder rækkerne over klip i tabet, uden og med vægt? (som i trin 1, summeret over folds)
tab_over, tab_alle, tab_vægt_over, tab_vægt_alle = 0, 0, 0, 0
for _, fold in træning.groupby(['val_år', 'måned']):
    tab = (fold['vækst'] - fold['vækst'].mean()) ** 2
    vægt = fold['rest_sidste_år'] / fold['rest_sidste_år'].mean()
    tab_vægt = vægt * (fold['vækst'] - (vægt * fold['vækst']).sum() / vægt.sum()) ** 2
    over = fold['vækst'] > KLIP
    tab_over += tab[over].sum()
    tab_alle += tab.sum()
    tab_vægt_over += tab_vægt[over].sum()
    tab_vægt_alle += tab_vægt.sum()

tabel_3 = pd.DataFrame({
    'Rækker over klip': [len(over_klip)],
    'Alle rækker': [len(unikke)],
    'Andel af udgiften forrige år (%)': [over_klip['rest_sidste_år'].sum() / unikke['rest_sidste_år'].sum() * 100],
    '99,9 %-fraktil af væksten': [unikke['vækst'].quantile(0.999)],
    'Andel af tabet uden vægt (%)': [tab_over / tab_alle * 100],
    'Andel af tabet med vægt (%)': [tab_vægt_over / tab_vægt_alle * 100],
})
print(f'\nSpørgsmål 3: Træningsrækker med vækst over {KLIP}')
print(tabel_3.round(4).to_string(index=False))


# ==================================================
# SPØRGSMÅL 4: VED MODELLEN MERE OM VÆKSTEN MED VÆGT?
# ==================================================
prognoser = kørsler[VÆGT]['Pr gruppe']
prognoser = prognoser[prognoser['rest_sidste_år'] > 0].copy()
prognoser['vækst_forudsagt'] = prognoser['prognose_rest'] / prognoser['rest_sidste_år']
prognoser['vækst_faktisk'] = prognoser['faktisk_rest'] / prognoser['rest_sidste_år']
store = prognoser[prognoser['rest_sidste_år'] > MIN_STØRRELSE]
korrelation = store['vækst_forudsagt'].corr(store['vækst_faktisk'])
eksempel = prognoser[(prognoser['område'] == VAL_REGION) & (prognoser['atc3'] == EKSEMPEL_ATC3)]
tabel_4 = eksempel[['år', 'måned', 'vækst_forudsagt', 'vækst_faktisk']].sort_values(['år', 'måned'])
print(f'\nSpørgsmål 4: Korrelation mellem forudsagt og faktisk vækst med vægt (serier over 1 mio. kr.): {korrelation:.2f}')
print(f'{EKSEMPEL_ATC3} i {VAL_REGION}:')
print(tabel_4.round(2).to_string(index=False))


# ==================================================
# GEM
# ==================================================
with pd.ExcelWriter(TABELFIL) as excel:
    tabel_1.to_excel(excel, sheet_name='1 MAE')
    tabel_2.to_excel(excel, sheet_name='2 Effektivt antal serier', index=False)
    tabel_3.to_excel(excel, sheet_name='3 Klip', index=False)
    pd.DataFrame({'Serier': [len(store)], 'Korrelation': [korrelation]}).to_excel(excel, sheet_name='4 Korrelation', index=False)
    tabel_4.to_excel(excel, sheet_name='4 Eksempel A10B', index=False)
print('\nGemt:')
print('  Tabeller:', TABELFIL)
