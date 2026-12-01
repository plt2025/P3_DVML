import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from analyse_faelles_pris_og_maengde import pris_og_mængde_pr_serie

# ==================================================
# ANALYSE TRIN 3: PRISINDEKS
# Rapport: afsnit Trin 3 (sec:md-trin3)
# Spørgsmål:
#   1. Hvor meget bedre bliver modellen med prisindeks?                     -> tab:md-trin3
#   2. Kan modellen nu skelne serier, der vokser, fra serier, der falder?   -> fig:trin3-vaekst
#   3. Eksempel: A10B i Nordjylland 2024                                    -> tab:trin3-a10b
#   4. Hvad gør vægten? (ekstreme prognoser uden vægt)
#   5. Hvad mangler modellen nu? Pris og mængde efter afskæringen           -> fig:trin3-rest
# Læser: resultater/run01, run20ny, run31, run34, run35 (.xlsx) og data/data_20261007.parquet
# Gemmer: resultater/analyse_trin3_prisindeks.xlsx,
#         resultater/figurer/figur_trin3_vaekst.pdf og figur_trin3_rest.pdf
# Kræver analyse_faelles_pris_og_maengde.py i samme mappe. Der trænes ingen modeller her.
# ==================================================

# Find projektmappen P3_DVML (scriptet ligger i undermappen Analyse)
try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:
    project_root = Path.cwd()

RESULTATER = project_root / 'resultater'
FIGURER = RESULTATER / 'figurer'
FIGURER.mkdir(exist_ok=True)
PRODUKTDATA = project_root / 'data' / 'data_20261007.parquet'
TABELFIL = RESULTATER / 'analyse_trin3_prisindeks.xlsx'

# Kørsler. Navn i tabellerne -> filnavn i resultater/ (uden .xlsx)
KØRSLER = {
    'Trin 0: kendt_i_år, kroner-target': 'run01',
    'Trin 2: kendt_i_år': 'run20(ny)',
    '+ prisindeks': 'run31',
    '+ prisindeks, uden vægt': 'run35',
    '+ prisindeks, kroner-target': 'run34',
}
TRIN_2 = 'Trin 2: kendt_i_år'
TRIN_3 = '+ prisindeks'         # Den valgte model
UDEN_VÆGT = '+ prisindeks, uden vægt'
VAL_REGION = 'Region Nordjylland'
EKSEMPEL_ATC3 = 'A10B'
MIN_STØRRELSE = 1_000_000       # Kun serier over 1 mio. kr. forrige år i spørgsmål 2, 4 og 5
MÅNEDSNAVN = {1: 'jan', 4: 'apr', 7: 'jul'}

BLÅ, ORANGE, TEKST, TEKST_SVAG, GITTER = '#257de0', '#f47230', '#191919', '#666666', '#e5e5e5'


def læs_kørsel(fil):
    """Alle ark i én resultatfil fra hovedscriptet. Ordbog: arkets navn -> tabel."""
    ark = pd.read_excel(RESULTATER / f'{fil}.xlsx', sheet_name=None)
    g = ark['Pr gruppe']
    g = g[g['rest_sidste_år'] > 0].copy()
    g['vækst_forudsagt'] = g['prognose_rest'] / g['rest_sidste_år']
    g['vækst_faktisk'] = g['faktisk_rest'] / g['rest_sidste_år']
    ark['Pr gruppe'] = g
    return ark


def komma(v, _=None):
    return f'{v:.1f}'.replace('.', ',')


def pæn_akse(akse):
    akse.grid(color=GITTER, linewidth=0.8)
    akse.set_axisbelow(True)
    for kant in ['top', 'right']:
        akse.spines[kant].set_visible(False)
    for kant in ['left', 'bottom']:
        akse.spines[kant].set_color(GITTER)
    akse.tick_params(colors=TEKST_SVAG)
    akse.xaxis.set_major_formatter(plt.FuncFormatter(komma))
    akse.yaxis.set_major_formatter(plt.FuncFormatter(komma))


kørsler = {navn: læs_kørsel(fil) for navn, fil in KØRSLER.items()}


# ==================================================
# SPØRGSMÅL 1: MAE OG ANTAL FOLDS, HVOR MODELLEN SLÅR DEN NAIVE PROGNOSE
# ==================================================
rækker = {}
for navn, ark in kørsler.items():
    nord = ark['Pr fold og region'][ark['Pr fold og region']['område'] == VAL_REGION]
    rækker[navn] = {f'NJ m{m}': fejl.abs().mean() for m, fejl in nord.groupby('måned')['fejl_mio']}
    rækker[navn]['Slår naiv (af 9)'] = (nord['fejl_mio'].abs() < nord['fejl_naiv_mio'].abs()).sum()
rækker['Naiv'] = {f'NJ m{m}': fejl.abs().mean() for m, fejl in nord.groupby('måned')['fejl_naiv_mio']}
tabel_1 = pd.DataFrame(rækker).T
print(f'\nSpørgsmål 1: MAE (mio. kr.), {VAL_REGION} 2022-2024')
print(tabel_1.round(1).to_string())


# ==================================================
# SPØRGSMÅL 2: KORRELATION MELLEM FORUDSAGT OG FAKTISK VÆKST, TRIN 2 OG TRIN 3
# ==================================================
def store_serier(navn):
    g = kørsler[navn]['Pr gruppe']
    return g[g['rest_sidste_år'] > MIN_STØRRELSE]


tabel_2 = pd.DataFrame({navn: {'Serier': len(store_serier(navn)),
                               'Korrelation': store_serier(navn)['vækst_forudsagt'].corr(store_serier(navn)['vækst_faktisk'])}
                        for navn in [TRIN_2, TRIN_3]}).T
print('\nSpørgsmål 2: Korrelation mellem forudsagt og faktisk vækst, serier over 1 mio. kr.')
print(tabel_2.round(2).to_string())

GRÆNSE = (0.4, 2.0)
fig, akser = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for akse, (navn, titel) in zip(akser, [(TRIN_2, 'Trin 2'), (TRIN_3, 'Trin 3 med prisindeks')]):
    s = store_serier(navn)
    e = kørsler[navn]['Pr gruppe']
    e = e[(e['område'] == VAL_REGION) & (e['atc3'] == EKSEMPEL_ATC3)]
    akse.scatter(s['vækst_faktisk'], s['vækst_forudsagt'], s=12, color=BLÅ, alpha=0.25, linewidths=0,
                 label='Serier over 1 mio. kr.')
    akse.scatter(e['vækst_faktisk'], e['vækst_forudsagt'], s=60, color=ORANGE, edgecolors='white',
                 linewidths=1.5, zorder=3, label=f'{EKSEMPEL_ATC3}, Nordjylland')
    for _, r in e[e['måned'] == 1].iterrows():
        akse.annotate(str(r['år']), (r['vækst_faktisk'], r['vækst_forudsagt']), xytext=(6, 6),
                      textcoords='offset points', fontsize=9, color=TEKST)
    akse.plot(GRÆNSE, GRÆNSE, color=TEKST_SVAG, linestyle='--', linewidth=1, label='Perfekt prognose')
    akse.set_xlim(GRÆNSE)
    akse.set_ylim(GRÆNSE)
    korrelation = f"{tabel_2.loc[navn, 'Korrelation']:.2f}".replace('.', ',')
    akse.set_title(f'{titel} (korrelation {korrelation})', fontsize=11, color=TEKST, loc='left')
    akse.set_xlabel('Faktisk vækst', color=TEKST_SVAG)
    pæn_akse(akse)
akser[0].set_ylabel('Forudsagt vækst', color=TEKST_SVAG)
akser[0].legend(frameon=False, loc='upper left', labelcolor=TEKST)
fig.tight_layout()
figur_vækst = FIGURER / 'figur_trin3_vaekst.pdf'
fig.savefig(figur_vækst)
fig.savefig(figur_vækst.with_suffix('.png'), dpi=150)
plt.close(fig)


# ==================================================
# SPØRGSMÅL 3: A10B I NORDJYLLAND
# ==================================================
def eksempel(navn):
    g = kørsler[navn]['Pr gruppe']
    return g[(g['område'] == VAL_REGION) & (g['atc3'] == EKSEMPEL_ATC3)].set_index(['år', 'måned'])


tabel_3 = pd.DataFrame({
    'Prisindeks': eksempel(TRIN_3)['prisindeks'],
    'Forudsagt trin 2': eksempel(TRIN_2)['vækst_forudsagt'],
    'Forudsagt trin 3': eksempel(TRIN_3)['vækst_forudsagt'],
    'Faktisk vækst': eksempel(TRIN_3)['vækst_faktisk'],
})
print(f'\nSpørgsmål 3: {EKSEMPEL_ATC3} i {VAL_REGION} (rapporten viser 2024)')
print(tabel_3.round(2).to_string())


# ==================================================
# SPØRGSMÅL 4: EKSTREME PROGNOSER UDEN OG MED VÆGT
# ==================================================
tabel_4 = pd.DataFrame({navn: {'Serier over 1 mio. kr.': len(store_serier(navn)),
                               'Forudsagt vækst over 2': (store_serier(navn)['vækst_forudsagt'] > 2).sum()}
                        for navn in [UDEN_VÆGT, TRIN_3]}).T
print('\nSpørgsmål 4: Serier, der får forudsagt mere end en fordobling')
print(tabel_4.to_string())


# ==================================================
# SPØRGSMÅL 5: HVAD MANGLER MODELLEN NU?
# ==================================================
# Faktisk / forudsagt vækst sammenlignes med pris og mængde efter afskæringen.
# De kendes først, når året er gået, og bruges kun her i fejlanalysen.
pris_mængde = pris_og_mængde_pr_serie(PRODUKTDATA)
D = store_serier(TRIN_3)
D = D[(D['prognose_rest'] > 0) & (D['faktisk_rest'] > 0)].merge(
    pris_mængde, on=['område', 'atc3', 'år', 'måned'], how='left')
D['faktisk_over_forudsagt'] = D['faktisk_rest'] / D['prognose_rest']      # over 1: prognosen var for lav
D['fejl_mio'] = (D['faktisk_rest'] - D['prognose_rest']).abs() / 1e6

# A: Nordjyllands største fejl. Første række i rapporten: A10B januar 2024, 0,91 * 0,78 * 1,07 = 0,76
nord = D[D['område'] == VAL_REGION]
tabel_5a = nord.nlargest(8, 'fejl_mio')[['atc3', 'år', 'måned', 'prisindeks', 'orakel_pris_efter_afskæring',
                                         'orakel_mængde_rest', 'vækst_faktisk', 'vækst_forudsagt',
                                         'faktisk_over_forudsagt', 'fejl_mio']]
print(f'\nSpørgsmål 5A: {VAL_REGION}s største fejl og pris og mængde efter afskæringen')
print(tabel_5a.round(2).to_string(index=False))

# B: Hvor tæt følger fejlen pris og mængde efter afskæringen? (rangkorrelation, til dokumentation)
tabel_5b = pd.DataFrame({
    'Rangkorrelation med faktisk/forudsagt': {kol: D[kol].corr(D['faktisk_over_forudsagt'], method='spearman')
                                              for kol in ['orakel_pris_efter_afskæring', 'orakel_mængde_rest']},
    'Typisk ændring (%)': {kol: (D[kol] - 1).abs().median() * 100
                           for kol in ['orakel_pris_efter_afskæring', 'orakel_mængde_rest']},
})
print('\nSpørgsmål 5B: Sammenhæng mellem fejlen og pris og mængde efter afskæringen')
print(tabel_5b.round(2).to_string())

# C: Figur med Nordjyllands fem største fejl fremhævet
GRÆNSE = (0.5, 1.7)
største = nord.nlargest(5, 'fejl_mio')
paneler = {'Prisændring efter afskæringen': ('orakel_pris_efter_afskæring', 'Pris i resten af året mod prisen ved afskæringen'),
           'Mængdeændring i resten af året': ('orakel_mængde_rest', 'Mængde i resten af året mod samme måneder forrige år')}
fig, akser = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
for akse, (titel, (kol, x_tekst)) in zip(akser, paneler.items()):
    akse.scatter(D[kol], D['faktisk_over_forudsagt'], s=8, color=BLÅ, alpha=0.25, linewidths=0,
                 label='Serier over 1 mio. kr.')
    akse.scatter(største[kol], største['faktisk_over_forudsagt'], s=55, color=ORANGE, edgecolors='white',
                 linewidths=1.2, zorder=3, label='Nordjyllands fem største fejl')
    for _, r in største.iterrows():
        tekst = f"{r['atc3']} {MÅNEDSNAVN[r['måned']]} {r['år']}"
        if r['atc3'] == 'A10B' and r['år'] == 2023 and r['måned'] == 4:
            flyt = (-6, 4)
        elif r['atc3'] == 'A10B' and r['år'] == 2023:
            flyt = (6, -10)
        else:
            flyt = (6, 4)
        akse.annotate(tekst, (r[kol], r['faktisk_over_forudsagt']), xytext=flyt, textcoords='offset points',
                      fontsize=8, color=TEKST, ha='right' if flyt[0] < 0 else 'left')
    akse.plot(GRÆNSE, GRÆNSE, linestyle='--', color=TEKST_SVAG, linewidth=1, label='Fejlen svarer til ændringen')
    akse.set_xlim(GRÆNSE)
    akse.set_ylim(GRÆNSE)
    akse.set_title(titel, loc='left', fontsize=11, color=TEKST)
    akse.set_xlabel(x_tekst + ' (1 = uændret)', color=TEKST_SVAG, fontsize=9)
    pæn_akse(akse)
akser[0].set_ylabel('Faktisk / forudsagt vækst', color=TEKST_SVAG)
akser[0].legend(frameon=False, loc='upper left', fontsize=8, labelcolor=TEKST)
fig.tight_layout()
figur_rest = FIGURER / 'figur_trin3_rest.pdf'
fig.savefig(figur_rest)
fig.savefig(figur_rest.with_suffix('.png'), dpi=150)
plt.close(fig)
inden_for = (D['orakel_pris_efter_afskæring'].between(*GRÆNSE) & D['orakel_mængde_rest'].between(*GRÆNSE)
             & D['faktisk_over_forudsagt'].between(*GRÆNSE)).mean()
print(f'\nFigur over resterende fejl: {inden_for:.0%} af punkterne ligger inden for akserne')


# ==================================================
# GEM
# ==================================================
with pd.ExcelWriter(TABELFIL) as excel:
    tabel_1.to_excel(excel, sheet_name='1 MAE')
    tabel_2.to_excel(excel, sheet_name='2 Korrelation')
    tabel_3.to_excel(excel, sheet_name='3 Eksempel A10B')
    tabel_4.to_excel(excel, sheet_name='4 Ekstreme prognoser')
    tabel_5a.to_excel(excel, sheet_name='5A Største fejl NJ', index=False)
    tabel_5b.to_excel(excel, sheet_name='5B Pris og mængde')
    D[['område', 'atc3', 'år', 'måned', 'orakel_pris_efter_afskæring', 'orakel_mængde_rest',
       'faktisk_over_forudsagt']].to_excel(excel, sheet_name='5C Figur punkter', index=False)
print('\nGemt:')
print('  Tabeller:', TABELFIL)
print('  Figurer: ', figur_vækst, 'og', figur_rest)
