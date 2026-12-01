import pandas as pd
from pathlib import Path

# ==================================================
# ANALYSE TRIN 1: VÆKST-TARGET
# Rapport: afsnit Trin 1 (sec:md-trin1)
# Spørgsmål:
#   1. Bliver modellen bedre med vækst-target?                              -> tab:md-trin1
#   2. Hvor mange træningsrækker fjerner beløbsminimummet på 1.000 kr.?
#   3. Kan modellen skelne serier, der vokser, fra serier, der falder?
#   4. Eksempel: A10B i Nordjylland
#   5. Hvilke serier fylder mest i træningstabet, uden og med vægt?         -> tab:md-tab-stoerrelse
#      (tabellen står i trin 1 og bruges også i trin 2)
# Læser: resultater/run01.xlsx (trin 0) og run13.xlsx (trin 1)
# Gemmer: resultater/analyse_trin1_vaekst_target.xlsx
# Der trænes ingen modeller her.
# ==================================================

# Find projektmappen P3_DVML (scriptet ligger i undermappen Analyse)
try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:
    project_root = Path.cwd()

RESULTATER = project_root / 'resultater'
TABELFIL = RESULTATER / 'analyse_trin1_vaekst_target.xlsx'

# Kørsler. Navn i tabellerne -> filnavn i resultater/ (uden .xlsx)
KØRSLER = {
    'Trin 0': 'run01',          # Kroner-target, kendt_i_år, exact greedy
    'Trin 1': 'run13',          # Vækst-target, kendt_i_år, exact greedy, beløbsminimum 1.000 kr.
}
TRIN_1 = 'Trin 1'
VAL_REGION = 'Region Nordjylland'
EKSEMPEL_ATC3 = 'A10B'
MIN_STØRRELSE = 1_000_000       # Spørgsmål 3: kun serier over 1 mio. kr. forrige år


def læs_kørsel(fil):
    """Alle ark i én resultatfil fra hovedscriptet. Ordbog: arkets navn -> tabel."""
    return pd.read_excel(RESULTATER / f'{fil}.xlsx', sheet_name=None)


kørsler = {navn: læs_kørsel(fil) for navn, fil in KØRSLER.items()}

# Vækst for hver serie i valideringen, trin 1
prognoser = kørsler[TRIN_1]['Pr gruppe']
prognoser = prognoser[prognoser['rest_sidste_år'] > 0].copy()
prognoser['vækst_forudsagt'] = prognoser['prognose_rest'] / prognoser['rest_sidste_år']
prognoser['vækst_faktisk'] = prognoser['faktisk_rest'] / prognoser['rest_sidste_år']


# ==================================================
# SPØRGSMÅL 1: MAE FOR TRIN 0, TRIN 1 OG DEN NAIVE PROGNOSE
# ==================================================
kolonner = {}
for navn, ark in kørsler.items():
    nord = ark['Pr fold og region'][ark['Pr fold og region']['område'] == VAL_REGION]
    kolonner[navn] = nord.groupby('måned')['fejl_mio'].apply(lambda x: x.abs().mean())
kolonner['Naiv'] = nord.groupby('måned')['fejl_naiv_mio'].apply(lambda x: x.abs().mean())
tabel_1 = pd.DataFrame(kolonner)
print(f'\nSpørgsmål 1: MAE (mio. kr.), {VAL_REGION} 2022-2024')
print(tabel_1.round(1).to_string())


# ==================================================
# SPØRGSMÅL 2: BELØBSMINIMUM
# ==================================================
# Hver træningsrække tælles én gang, selvom den indgår i flere folds
alle_rækker = kørsler[TRIN_1]['Træning'].drop_duplicates(['område', 'atc3', 'år', 'måned'])
udeladt = alle_rækker[~alle_rækker['med_i_træning']]
vækst_udeladt = udeladt['rest_året'] / udeladt['rest_sidste_år'].where(udeladt['rest_sidste_år'] > 0)
tabel_2 = pd.DataFrame({
    'Udeladte rækker': [len(udeladt)],
    'Alle rækker': [len(alle_rækker)],
    'Andel af rækkerne (%)': [len(udeladt) / len(alle_rækker) * 100],
    'Andel af udgiften forrige år (%)': [udeladt['rest_sidste_år'].sum() / alle_rækker['rest_sidste_år'].sum() * 100],
    'Største vækst blandt de udeladte': [vækst_udeladt.max()],
})
print('\nSpørgsmål 2: Træningsrækker med højst 1.000 kr. forrige år')
print(tabel_2.round(4).to_string(index=False))


# ==================================================
# SPØRGSMÅL 3: KAN MODELLEN SKELNE SERIER, DER VOKSER, FRA SERIER, DER FALDER?
# ==================================================
store = prognoser[prognoser['rest_sidste_år'] > MIN_STØRRELSE]
korrelation = store['vækst_forudsagt'].corr(store['vækst_faktisk'])
tabel_3 = pd.DataFrame({'Serier over 1 mio. kr. (alle regioner og folds)': [len(store)],
                        'Korrelation, forudsagt og faktisk vækst': [korrelation]})
print('\nSpørgsmål 3:')
print(tabel_3.round(2).to_string(index=False))


# ==================================================
# SPØRGSMÅL 4: EKSEMPEL, A10B I NORDJYLLAND
# ==================================================
eksempel = prognoser[(prognoser['område'] == VAL_REGION) & (prognoser['atc3'] == EKSEMPEL_ATC3)]
tabel_4 = eksempel[['år', 'måned', 'vækst_forudsagt', 'vækst_faktisk']].sort_values(['år', 'måned'])
print(f'\nSpørgsmål 4: {EKSEMPEL_ATC3} i {VAL_REGION}. 1,07 betyder 7 % vækst')
print(tabel_4.round(2).to_string(index=False))


# ==================================================
# SPØRGSMÅL 5: HVILKE SERIER FYLDER MEST I TRÆNINGSTABET?
# ==================================================
# Tabet før modellen har lært noget: hver rækkes kvadrerede afvigelse fra den gennemsnitlige vækst.
# Med vægt ganges afvigelsen med vægten (rest_sidste_år / gennemsnittet i foldet, som i hovedscriptet).
# Rækkerne deles i fem lige store grupper efter størrelse (rest_sidste_år) i hvert fold.
træning = kørsler[TRIN_1]['Træning']
træning = træning[træning['med_i_træning']].copy()
træning['vækst'] = træning['rest_året'] / træning['rest_sidste_år']
dele = []
for (val_år, måned), fold in træning.groupby(['val_år', 'måned']):
    fold = fold.copy()
    fold['tab'] = (fold['vækst'] - fold['vækst'].mean()) ** 2
    fold['vægt'] = fold['rest_sidste_år'] / fold['rest_sidste_år'].mean()
    vægtet_gennemsnit = (fold['vægt'] * fold['vækst']).sum() / fold['vægt'].sum()
    fold['tab_vægt'] = fold['vægt'] * (fold['vækst'] - vægtet_gennemsnit) ** 2
    fold['størrelse'] = pd.qcut(fold['rest_sidste_år'], 5,
                                labels=['Mindste 20 %', '20-40 %', '40-60 %', '60-80 %', 'Største 20 %'])
    dele.append(fold)
træning = pd.concat(dele)
pr_størrelse = træning.groupby('størrelse', observed=True)
tabel_5 = pd.DataFrame({
    'Udgift (%)': pr_størrelse['rest_sidste_år'].sum() / træning['rest_sidste_år'].sum() * 100,
    'Tab uden vægt (%)': pr_størrelse['tab'].sum() / træning['tab'].sum() * 100,
    'Tab med vægt (%)': pr_størrelse['tab_vægt'].sum() / træning['tab_vægt'].sum() * 100,
})
print('\nSpørgsmål 5: Andel af udgiften og af træningstabet, fem størrelsesgrupper, alle folds')
print(tabel_5.round(2).to_string())


# ==================================================
# GEM
# ==================================================
with pd.ExcelWriter(TABELFIL) as excel:
    tabel_1.to_excel(excel, sheet_name='1 MAE')
    tabel_2.to_excel(excel, sheet_name='2 Beløbsminimum', index=False)
    tabel_3.to_excel(excel, sheet_name='3 Korrelation', index=False)
    tabel_4.to_excel(excel, sheet_name='4 Eksempel A10B', index=False)
    tabel_5.to_excel(excel, sheet_name='5 Tab pr størrelse')
print('\nGemt:')
print('  Tabeller:', TABELFIL)
