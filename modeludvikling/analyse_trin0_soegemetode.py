import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# ANALYSE TRIN 0: BASISMODEL OG SØGEMETODE (hist, approx, exact greedy)
# Rapport: afsnit Trin 0 (sec:md-trin0)
# Spørgsmål:
#   1. Hvor stor er basismodellens fejl i forhold til den naive prognose?  -> tab:md-trin0
#   2. Hvor meget ændrer søgemetoden fejlen?                               -> tab:md-trin0-soeg
#   3. Hvor meget af tabet ligger hos de største serier?
#   4. Samler hist de største serier i få trin med samme prognose?         -> fig:trappe-hist
#   5. A10B i januar 2023 og 2024: loftet med exact og manglende ekstrapolation med hist
# Læser: resultater/run00.xlsx-run04.xlsx
# Gemmer: resultater/analyse_trin0_soegemetode.xlsx og resultater/figurer/figur_trappe_hist.pdf
# Der trænes ingen modeller her.
# ==================================================

# Find projektmappen P3_DVML (scriptet ligger i undermappen Analyse)
try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:
    project_root = Path.cwd()

RESULTATER = project_root / 'resultater'
FIGURER = RESULTATER / 'figurer'
FIGURER.mkdir(exist_ok=True)
TABELFIL = RESULTATER / 'analyse_trin0_soegemetode.xlsx'

# Kørsler. Navn i tabellerne -> filnavn i resultater/ (uden .xlsx). Alle med kroner-target og kendt_i_år
KØRSLER = {
    'hist (256 bins)': 'run00',
    'Exact greedy': 'run01',
    'approx': 'run02',
    'hist (1.024 bins)': 'run03',
    'hist (2.048 bins)': 'run04',
}
HIST = 'hist (256 bins)'
EXACT = 'Exact greedy'          # Den valgte søgemetode
VAL_REGION = 'Region Nordjylland'
FOLD = (2024, 1)                # (valideringsår, afskæringsmåned) til spørgsmål 4
KENDTE_MÅNEDER = {1: 'januar', 4: 'januar-april', 7: 'januar-juli'}

BLÅ, ORANGE, TEKST, TEKST_SVAG, GITTER = '#257de0', '#f47230', '#191919', '#666666', '#e5e5e5'


def læs_kørsel(fil):
    """Alle ark i én resultatfil fra hovedscriptet. Ordbog: arkets navn -> tabel."""
    return pd.read_excel(RESULTATER / f'{fil}.xlsx', sheet_name=None)


kørsler = {navn: læs_kørsel(fil) for navn, fil in KØRSLER.items()}


# ==================================================
# SPØRGSMÅL 1: BASISMODELLENS FEJL MOD DEN NAIVE PROGNOSE (exact greedy)
# ==================================================
folds = kørsler[EXACT]['Pr fold og region']
nord = folds[folds['område'] == VAL_REGION]
pr_måned = nord.groupby('måned')
tabel_1 = pd.DataFrame({
    'MAE model (mio. kr.)': pr_måned['fejl_mio'].apply(lambda x: x.abs().mean()),
    'MAE naiv (mio. kr.)': pr_måned['fejl_naiv_mio'].apply(lambda x: x.abs().mean()),
    'MAPE model (%)': pr_måned['fejl_%'].apply(lambda x: x.abs().mean()),
    'MAPE naiv (%)': pr_måned['fejl_naiv_%'].apply(lambda x: x.abs().mean()),
    'ME model (mio. kr.)': pr_måned['fejl_mio'].mean(),             # > 0: prognosen er for høj i gennemsnit
})
print(f'\nSpørgsmål 1: Basismodellen med exact greedy, {VAL_REGION} 2022-2024')
print(tabel_1.round(2).to_string())


# ==================================================
# SPØRGSMÅL 2: SØGEMETODE
# ==================================================
rækker = {}
for navn, ark in kørsler.items():
    f = ark['Pr fold og region']
    rækker[navn] = {'Nordjylland': f.loc[f['område'] == VAL_REGION, 'fejl_mio'].abs().mean(),
                    'Alle regioner': f['fejl_mio'].abs().mean()}
rækker['Naiv'] = {'Nordjylland': nord['fejl_naiv_mio'].abs().mean(),    # Den naive er ens i alle kørsler
                  'Alle regioner': folds['fejl_naiv_mio'].abs().mean()}
tabel_2 = pd.DataFrame(rækker).T
print('\nSpørgsmål 2: MAE (mio. kr.), gennemsnit over måned 1, 4 og 7 og årene 2022-2024')
print(tabel_2.round(1).to_string())


# ==================================================
# SPØRGSMÅL 3: HVOR MEGET AF TABET LIGGER HOS DE STØRSTE SERIER? (kroner-target)
# ==================================================
# Tabet før modellen har lært noget: hver rækkes kvadrerede afvigelse fra gennemsnittet
træning = kørsler[HIST]['Træning']
rækker = []
for (val_år, måned), fold in træning.groupby(['val_år', 'måned']):
    afvigelse = (fold['rest_året'] - fold['rest_året'].mean()) ** 2
    antal_top5 = int(len(fold) * 0.05)
    rækker.append({'Valideringsår': val_år, 'Måned': måned, 'Træningsrækker': len(fold),
                   'Rækker i top 5 %': antal_top5,
                   'Top 5 % andel af tabet (%)': afvigelse.nlargest(antal_top5).sum() / afvigelse.sum() * 100})
tabel_3 = pd.DataFrame(rækker)
print('\nSpørgsmål 3: De 5 % største træningsrækkers andel af tabet, kroner-target')
print(tabel_3.round(1).to_string(index=False))


# ==================================================
# SPØRGSMÅL 4: TRAPPEEFFEKTEN I FOLD 2024, JANUAR
# ==================================================
def prognoser_i_fold(navn):
    g = kørsler[navn]['Pr gruppe']
    g = g[(g['år'] == FOLD[0]) & (g['måned'] == FOLD[1])].copy()
    grænser = [0, 0.50, 0.80, 0.95, 1]
    g['størrelse'] = pd.qcut(g['kendt_i_år'].rank(method='first'), grænser,
                             labels=['Nederste 50 %', '50-80 %', '80-95 %', 'Øverste 5 %'])
    return g


hist, exact = prognoser_i_fold(HIST), prognoser_i_fold(EXACT)


def antal_forskellige(d):
    """Antal forskellige prognoser pr. størrelsesklasse. Ens til nærmeste krone tæller som én."""
    return d.groupby('størrelse', observed=True)['prognose_rest'].agg(lambda p: p.round(0).nunique())


tabel_4a = pd.DataFrame({'Serier': hist.groupby('størrelse', observed=True).size(),
                         'Forskellige prognoser, hist': antal_forskellige(hist),
                         'Forskellige prognoser, exact': antal_forskellige(exact)})
print(f'\nSpørgsmål 4A: Forskellige prognoser pr. størrelsesklasse, fold {FOLD[0]} måned {FOLD[1]}, alle regioner')
print(tabel_4a.to_string())


def øverste_trin(d):
    """Serierne med den højeste prognose."""
    øverst = d[d['prognose_rest'].round(0) == d['prognose_rest'].round(0).max()]
    return {'Serier på øverste trin': len(øverst),
            'Mindste kendt_i_år (mio. kr.)': øverst['kendt_i_år'].min() / 1e6,
            'Største kendt_i_år (mio. kr.)': øverst['kendt_i_år'].max() / 1e6,
            'Prognose (mio. kr.)': øverst['prognose_rest'].iloc[0] / 1e6}


tabel_4b = pd.DataFrame({'hist': øverste_trin(hist), 'exact': øverste_trin(exact)})
print(f'\nSpørgsmål 4B: Det øverste trin, fold {FOLD[0]} måned {FOLD[1]}, alle regioner')
print(tabel_4b.round(2).to_string())

fig, akser = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for akse, d, titel in [(akser[0], hist, 'hist (256 bins)'), (akser[1], exact, 'exact greedy')]:
    største = d[d['størrelse'] == 'Øverste 5 %']
    antal = største['prognose_rest'].round(0).nunique()
    akse.scatter(største['kendt_i_år'] / 1e6, største['faktisk_rest'] / 1e6, s=40, facecolors='none',
                 edgecolors=ORANGE, linewidths=1.5, label='Faktisk rest af året', zorder=2)
    akse.scatter(største['kendt_i_år'] / 1e6, største['prognose_rest'] / 1e6, s=40, color=BLÅ,
                 edgecolors='white', linewidths=1, label='Prognose', zorder=3)
    akse.set_title(f'{titel}: {antal} forskellige prognoser for {len(største)} serier', fontsize=11, color=TEKST, loc='left')
    akse.set_xlabel(f'Kendt i år, {KENDTE_MÅNEDER[FOLD[1]]} (mio. kr.)', color=TEKST_SVAG)
    akse.grid(color=GITTER, linewidth=0.8)
    akse.set_axisbelow(True)
    for kant in ['top', 'right']:
        akse.spines[kant].set_visible(False)
    for kant in ['left', 'bottom']:
        akse.spines[kant].set_color(GITTER)
    akse.tick_params(colors=TEKST_SVAG)
akser[0].set_ylabel('Rest af året (mio. kr.)', color=TEKST_SVAG)
akser[0].legend(frameon=False, loc='upper left', labelcolor=TEKST)
fig.tight_layout()
figurfil = FIGURER / 'figur_trappe_hist.pdf'
fig.savefig(figurfil)
fig.savefig(figurfil.with_suffix('.png'), dpi=150)
plt.close(fig)


# ==================================================
# SPØRGSMÅL 5: A10B I JANUAR 2023 OG 2024
# ==================================================
# Rest / januar: hvor mange gange januar resten af året blev. Fejl = prognose minus faktisk
nøgle = ['område', 'atc3', 'år', 'måned']
a10b = kørsler[HIST]['Pr gruppe'][nøgle + ['kendt_i_år', 'faktisk_rest', 'prognose_rest']].merge(
    kørsler[EXACT]['Pr gruppe'][nøgle + ['prognose_rest']], on=nøgle, suffixes=(' hist', ' exact'))
a10b = a10b[(a10b['atc3'] == 'A10B') & (a10b['måned'] == 1) & (a10b['år'].isin([2023, 2024]))]
tabel_5 = pd.DataFrame({
    'Region': a10b['område'], 'År': a10b['år'],
    'Januar (mio. kr.)': a10b['kendt_i_år'] / 1e6,
    'Faktisk rest (mio. kr.)': a10b['faktisk_rest'] / 1e6,
    'Rest / januar': a10b['faktisk_rest'] / a10b['kendt_i_år'],
    'Prognose hist (mio. kr.)': a10b['prognose_rest hist'] / 1e6,
    'Prognose exact (mio. kr.)': a10b['prognose_rest exact'] / 1e6,
    'Fejl hist (mio. kr.)': (a10b['prognose_rest hist'] - a10b['faktisk_rest']) / 1e6,
    'Fejl exact (mio. kr.)': (a10b['prognose_rest exact'] - a10b['faktisk_rest']) / 1e6,
})
print('\nSpørgsmål 5: A10B i januar 2023 og 2024, alle regioner')
print(tabel_5.round(1).to_string(index=False))


# ==================================================
# GEM
# ==================================================
with pd.ExcelWriter(TABELFIL) as excel:
    tabel_1.to_excel(excel, sheet_name='1 Basismodel og naiv')
    tabel_2.to_excel(excel, sheet_name='2 Søgemetode')
    tabel_3.to_excel(excel, sheet_name='3 Tab hos største', index=False)
    tabel_4a.to_excel(excel, sheet_name='4A Forskellige prognoser')
    tabel_4b.to_excel(excel, sheet_name='4B Øverste trin')
    tabel_5.to_excel(excel, sheet_name='5 A10B januar', index=False)
print('\nGemt:')
print('  Tabeller:', TABELFIL)
print('  Figur:   ', figurfil)
