import pandas as pd
from pathlib import Path
import xgboost as xgb
import numpy as np

# --------------------------------------------------
# 1. HENT DATA
# --------------------------------------------------
DATAFILER = {
    'Beløb':   'data_atc3_20261203.parquet',
    'Mængder': 'data_atc3_maengde_20261203.parquet',
}
# Find projektmappen P3_DVML
try:
    project_root = Path(__file__).resolve().parent.parent    # Når scriptet køres som fil
except NameError:
    project_root = Path.cwd()                                # Når koden køres interaktivt

# Indlæs data
df     = pd.read_parquet(project_root / "data" / "data_atc3_20261203.parquet")          # Tabel 1: beløb
mængde = pd.read_parquet(project_root / "data" / "data_atc3_maengde_20261203.parquet")

# --------------------------------------------------
# 2. OPDEL DATA
# --------------------------------------------------

finalTestYear = 2025            # Året reserveres til den endelig test
incompleteYear = 2026           # Året er endnu ikke afsluttet

CV_DATA = df[df['år'] <  finalTestYear].copy()          # Opret CV data med alle observationer før 2025
TEST_DATA = df[df['år'] == finalTestYear].copy()        # Opret separat test data med observationer fra 2025
                                                        # År 2026 indgår ikke i CV_DATA eller TEST_DATA
CV_MÆNGDE = mængde[mængde['år'] < finalTestYear].copy()

valYears = [2022, 2023, 2024]   # År der bruges som valideringsår
cutoffs = [1, 4, 7]             # Sidste kendte måned ved hvert prognosetidspunkt
                                # Q1 = januar, Q2 = april, Q3 = juli



# ================ FEATURES ==================
# ============================================
 
FEATURES = ['kendt_i_år', 'pris_ændring_alle']        # De kolonner modellen må bruge
serie = ['område', 'atc3']
enhed = serie + ['mængdesalgsenhed']             # Til prisen: mængder lægges kun sammen inden for samme enhed
 
 
 
def lav_features(data, mængde, år, afskæringsmåned):
    grænse = pd.Period(year=år, month=afskæringsmåned, freq='M')
    kendt = data[data['periode'] <= grænse]          # Kun det der var kendt på tidspunktet
    i_år = kendt[kendt['år'] == år]
 
    X = i_år.groupby(serie)['tilskud'].sum().to_frame('kendt_i_år')
 
    # ======= Niveau =========
    seneste = i_år[i_år['periode'] == grænse].groupby(serie)['tilskud'].sum()
    X['niveau'] = np.log1p(seneste.reindex(X.index, fill_value=0).clip(lower=0))
 
    # ======= Rest forrige år, samme tid =========
    # ======= SKAL IKKE BRUGES, DÅRLIGST VED VALIDERING
    sidste_år = kendt[kendt['år'] == år - 1]
    rest_sidste_år_rækker = sidste_år[sidste_år['periode'].dt.month > afskæringsmåned]   # Rækkerne (bruges også til prisen)
    rest_sidste_år_sum = rest_sidste_år_rækker.groupby(serie)['tilskud'].sum()           # Summen pr. serie
    X['rest_sidste_år'] = rest_sidste_år_sum.reindex(X.index, fill_value=0)              # 0, hvis ingen udgifter sidste år
 
    # ======= kendte udgifter i år til og med måneden FØR cutoff =========
    minus_en = i_år[i_år['periode'] < grænse].groupby(serie)['tilskud'].sum()
    X['kendt_i_år_minus_en'] = minus_en.reindex(X.index, fill_value=0)
 
    # ======= Forrige måneds udgifter =========
    forrige = kendt[kendt['periode'] == grænse - 1].groupby(serie)['tilskud'].sum()
    X['forrige_måned'] = forrige.reindex(X.index, fill_value=0)

    # ======= Brugere i cutoff-måneden =========
    brugere = i_år[i_år['periode'] == grænse].groupby(serie)['brugere_sum'].sum()
    X['brugere_seneste'] = brugere.reindex(X.index, fill_value=0)

    # ======= Prisændring (fra mængdetabellen) =========
    m_kendt = mængde[mængde['periode'] <= grænse]
    m_rest_sidste_år = m_kendt[(m_kendt['år'] == år - 1) & (m_kendt['periode'].dt.month > afskæringsmåned)]
    m_seneste = m_kendt[m_kendt['periode'] == grænse]
    kurv = m_rest_sidste_år.groupby(enhed)[['tilskud', 'mængdesalg']].sum()
    kurv = kurv[(kurv['tilskud'] > 0) & (kurv['mængdesalg'] > 0)]
    nu = m_seneste.groupby(enhed)[['tilskud', 'mængdesalg']].sum()
    dagens_pris = nu['tilskud'] / nu['mængdesalg'].where(nu['mængdesalg'] > 0)
    kurv['til_dagens_pris'] = kurv['mængdesalg'] * dagens_pris
    kurv = kurv.dropna(subset=['til_dagens_pris'])
    s = kurv.groupby(level=serie)[['til_dagens_pris', 'tilskud']].sum()
    X['pris_ændring_alle'] = (s['til_dagens_pris'] / s['tilskud']).reindex(X.index)

    X['år'] = år
    return X.reset_index()



# --------------------------------------------------
# 3. GENNEMFØR TIDSBASERET CROSS-VALIDATION
# --------------------------------------------------

# Create Dictironaries til at gemme alle 9 datasplit

X_train_alle = {}                   # Features til træning
y_train_alle = {}                   # Målvariable til træning
X_val_alle = {}                     # Features yil validering
y_val_alle = {}                     # Faktiske målvariable til validering

fejl_alle = {}      # Fejl på Nordjyllands årsresultat for alle 9 folds

# A. GENNEMGÅ VALIDERINGSÅR OG PROGNOSETIDSPUNKTER

gruppe = ['område', 'atc3', 'år']   # Alle observationer med samme region, ATC3-gruppe og år samles.

for år in valYears:                             # 2022, 2023, 2024
    for afskæringsmåned in cutoffs:             # Januar, april og juli

        # Sidste måned med tilgængelige udgifter
        grænse = pd.Period(
            year=år,
            month=afskæringsmåned,
            freq='M'
        )

        # Kun observationer, som er kendte på tidspunktet
        kendt = CV_DATA[CV_DATA['periode'] <= grænse]

        # Ukendte måneder i valideringsåret (facit)
        skjult = CV_DATA[
            (CV_DATA['år'] == år) &
            (CV_DATA['periode'] > grænse)
        ]


        # --------------------------------------------------
        # B. KONSTRUER TRÆNINGSDATA
        # --------------------------------------------------

        # Kun afsluttede år fra 2021 og frem
        # 2020 reserveres som historik til lag-features
        træningsdata = kendt[
            (kendt['år'] >= 2021) &
            (kendt['år'] < år)         # Træningsdata inderholder observationer fra alle regioner
        ]

        # X_train: 
        X_train = pd.concat([lav_features(kendt, CV_MÆNGDE, træningsår, afskæringsmåned)
            for træningsår in range(2021, år)]).sort_values(gruppe, ignore_index=True)

        # y_train: udgifter efter afskæringsmåned
        y_train = (
            træningsdata[
                træningsdata['periode'].dt.month > afskæringsmåned
            ]
            .groupby(gruppe)['tilskud']
            .sum()
            .reset_index(name='rest_året')
        )

        # Match X_train og y_train på region, ATC3 og år
        train_samlet = X_train.merge(y_train, on=gruppe, how='left')         # var 'inner'
        train_samlet['rest_året'] = train_samlet['rest_året'].fillna(0)

        # Adskil features og målvariabel
        X_train = train_samlet.drop(columns='rest_året')
        y_train = train_samlet[gruppe + ['rest_året']]

        # Gem træningsdata for det aktuelle fold
        X_train_alle[(år, afskæringsmåned)] = X_train
        y_train_alle[(år, afskæringsmåned)] = y_train


        # --------------------------------------------------
        # C. KONSTRUER VALIDERINGSDATA
        # --------------------------------------------------

        # Kun Nordjylland og det aktuelle valideringsår
        X_val = lav_features(kendt, CV_MÆNGDE, år, afskæringsmåned)
        X_val = X_val[X_val['område'] == 'Region Nordjylland']

        # y_val: faktisk sum af de ukendte måneder
        val_skjult = skjult[
            skjult['område'] == 'Region Nordjylland'        # sikre, at valideringen kun er for Nordjylland
        ]

        y_val = (
            val_skjult.groupby(gruppe)['tilskud']
            .sum()
            .reset_index(name='rest_året')
        )

        # Match features og målvariable på ATC3
        val_samlet = X_val.merge(y_val, on=gruppe, how='outer')
        fyld = ['kendt_i_år', 'niveau', 'rest_sidste_år', 'kendt_i_år_minus_en',
                'forrige_måned', 'brugere_seneste', 'rest_året']
        val_samlet[fyld] = val_samlet[fyld].fillna(0)                        # var .fillna(0) på alle kolonner

        # Adskil features og målvariabel
        X_val = val_samlet.drop(columns='rest_året')
        y_val = val_samlet[gruppe + ['rest_året']]

        # Gem valideringsdata
        X_val_alle[(år, afskæringsmåned)] = X_val
        y_val_alle[(år, afskæringsmåned)] = y_val


        # --------------------------------------------------
        # D. KONTROL
        # --------------------------------------------------

        print(
            år, afskæringsmåned,
            "| Træning:", len(X_train),     # Data modellen får lov at se
            "| Validering:", len(X_val)     # Data modellen får lov at se i valideringsåret
        )

        # Resultat for Q1 2022 viser
        # Træning: 809 og
        # Validering: 166, i.e.:
        # Træning: 809 Region x ATC3 x 2021
        # Validering: 166 ATC3 grupper i Nordjylland, 2022

        # Validering antallet varierer IKKE fra Q1 til Q3 fordi  beholder I alle ATC3-grupper, der har registrerede udgifter på et tidspunkt i året, uanset om de forekommer før eller efter afskæringsmåneden
        # Bemærk: En ATC3-gruppe, der kun har udgifter i januar, kan derfor blive udeladt med how='inner' /linje 145/ fra valideringen, hvis den ikke har registrerede udgifter i resten af året
        # Dette script bruger how='outer' /linje 145/

        # Dvs. det betyder ikke, at alle 166 ATC3-grupper var kendte ved Q1 2022.
        # Nogle grupper kan først forekomme senere på året


# --------------------------------------------------
# 4. MODELLEN 
# --------------------------------------------------

model = xgb.XGBRegressor(
    # Model og tabsfunktion
    booster='gbtree',                   # Træbaseret boosting. 'gblinear' og 'dart' findes stadig, men er udfaset
    objective='reg:squarederror',       # Tabsfunktion, fx 'reg:absoluteerror' (MAE), 'reg:pseudohubererror', 'reg:quantileerror', 'reg:tweedie'
    base_score=None,                    # Startforudsigelse. None = estimeres fra data
    eval_metric=None,                   # Metrik på eval_set. None = følger objective (rmse). Fx 'mae', 'rmse', 'mape'

    # Antal træer og læringsrate
    n_estimators=1000,                   # Antal boosting-runder (træer)
    learning_rate=0.2,                  # Bidrag pr. træ. Lavere (0.01-0.1) kræver flere træer, men generaliserer ofte bedre
    early_stopping_rounds=None,         # Stop når eval_set ikke forbedres i N runder. Kræver eval_set i fit()

    # Træernes struktur
    max_depth=6,                        # Maks. dybde. Højere = mere komplekse træer og større risiko for overfitting
    max_leaves=0,                       # Maks. antal blade. 0 = ingen grænse. Mest relevant med grow_policy='lossguide'
    min_child_weight=2,                 # Min. vægt i et blad (≈ antal rækker ved squarederror). Højere = mere forsigtig
    gamma=0,                            # Min. tabsreduktion for at splitte (alias min_split_loss). Højere = færre splits
    max_delta_step=0,                   # Loft over bladværdiernes størrelse. 0 = intet loft
    grow_policy='depthwise',            # 'depthwise' = niveau for niveau, 'lossguide' = bedste split først
    tree_method='exact',                 # Split-søgning: 'hist', 'approx' eller 'exact'
    max_bin=256,                        # Bins pr. feature i histogrammet. Flere = finere splits, men langsommere
    num_parallel_tree=1,                # Træer pr. runde. >1 giver en boosted random forest

    # Stikprøvetagning
    subsample=1,                        # Andel af rækker pr. træ. <1 mindsker overfitting
    sampling_method='uniform',          # 'uniform' eller 'gradient_based' (kun GPU)
    colsample_bytree=1,                 # Andel af features pr. træ
    colsample_bylevel=1,                # Andel af features pr. niveau (af dem, der er valgt til træet)
    colsample_bynode=1,                 # Andel af features pr. split (af dem, der er valgt til niveauet)

    # Regularisering
    reg_alpha=0,                        # L1 på bladværdier. Kan presse svage blade helt mod 0
    reg_lambda=1,                       # L2 på bladværdier. Højere = mindre og mere stabile bladværdier

    # Begrænsninger og feature-styring
    monotone_constraints=None,          # Tving retning pr. feature: 1 stigende, -1 faldende, 0 fri. Fx {'alder': 1}
    interaction_constraints=None,       # Hvilke features må indgå sammen i samme gren, fx [['a', 'b'], ['c']]
    feature_weights=None,               # Vægte for hvor ofte hver feature udtrækkes ved colsample_*
    feature_types=None,                 # Featuretyper: 'q' numerisk, 'c' kategorisk. None = læses fra data

    # Kategoriske features og manglende værdier
    enable_categorical=True,            # Brug pandas category-kolonner direkte, uden one-hot
    max_cat_to_onehot=4,                # Features med færre kategorier end dette splittes med one-hot
    max_cat_threshold=64,               # Maks. antal kategorier i ét split
    missing=float('nan'),               # Værdien der tolkes som manglende. Modellen lærer selv hvilken vej den sendes

    # Kun relevant ved klassifikation eller flere targets
    scale_pos_weight=1,                 # Vægt for den positive klasse. Lad den stå ved regression
    multi_strategy='one_output_per_tree',  # Ved flere targets: 'one_output_per_tree' eller 'multi_output_tree'

    # Dropout af træer (afløser booster='dart', som er udfaset). Slået fra, når rate_drop=0
    rate_drop=0.0,                      # Andel af tidligere træer, der droppes pr. runde
    skip_drop=0.0,                      # Sandsynlighed for at springe dropout over i en runde
    one_drop=False,                     # True = drop altid mindst ét træ pr. runde
    sample_type='uniform',              # Hvordan træer vælges til dropout: 'uniform' eller 'weighted'
    normalize_type='tree',              # Hvordan nye træer vægtes efter dropout: 'tree' eller 'forest'

    # Kun med det tilhørende objective. Angiv kun den, der passer, ellers giver det en advarsel
    # huber_slope=1.0,                  # reg:pseudohubererror: hvor tabet går fra kvadratisk til lineært
    # quantile_alpha=0.5,               # reg:quantileerror: hvilket kvantil. Har ingen default og skal angives
    # tweedie_variance_power=1.5,       # reg:tweedie: mellem 1 (tæt på Poisson) og 2 (tæt på gamma)

    # Øvrigt
    callbacks=None,                     # Liste af callbacks, fx EarlyStopping eller LearningRateScheduler
    importance_type=None,               # Mål i feature_importances_. None = 'gain'. Også 'weight', 'cover', 'total_gain', 'total_cover'
    random_state=0,                     # Seed (default None svarer til 0)
    n_jobs=None,                        # Antal CPU-tråde. None = alle kerner
    device='cpu',                       # 'cpu' eller 'cuda' (GPU)
    verbosity=1,                        # 0 tavs, 1 advarsler, 2 info, 3 debug
    validate_parameters=True,           # Advar om parametre, der ikke bliver brugt
)

# Hyperparameter tuning
lr_grid = [0.21,0.22,0.23,0.24,0.25,0.26,0.27,0.28,0.29]

tuning = {}                                              # Gemmer resultater pr. learning rate
fejl_pr_rl = {}                                          # Gemmer alle 9 folds pr. learning rate

for lr in lr_grid:                                       # Ydre loop: én learning rate ad gangen
    model.set_params(learning_rate=lr)
    fejl_lr = {}

    for (år, afskæringsmåned) in X_train_alle:           # Indre loop: alle 9 folds
        X_train = X_train_alle[(år, afskæringsmåned)]
        y_train = y_train_alle[(år, afskæringsmåned)]
        X_val = X_val_alle[(år, afskæringsmåned)]

        model.fit(X_train[FEATURES], y_train['rest_året'])
        pred = model.predict(X_val[FEATURES])

        nordjylland = CV_DATA[
            (CV_DATA['område'] == 'Region Nordjylland') &
            (CV_DATA['år'] == år)
        ]
        kendt_i_år = nordjylland[nordjylland['periode'].dt.month <= afskæringsmåned]['tilskud'].sum()
        årsresultat = nordjylland['tilskud'].sum()

        årsprognose = kendt_i_år + pred.sum()
        fejl = årsprognose - årsresultat

        fejl_lr[(år, afskæringsmåned)] = {               # <- fejl_lr, ikke fejl_alle
            'årsprognose': årsprognose,
            'årsresultat': årsresultat,
            'fejl': fejl,
            'fejl_pct': fejl / årsresultat * 100,
        }

    # EFTER det indre loop: gennemsnit over de 9 folds
    mae  = np.mean([abs(r['fejl']) for r in fejl_lr.values()]) / 1e6
    mape = np.mean([abs(r['fejl_pct']) for r in fejl_lr.values()])
    me   = np.mean([r['fejl'] for r in fejl_lr.values()]) / 1e6

    tuning[lr] = {'MAE': mae, 'MAPE': mape, 'ME': me}
    fejl_pr_lr[lr] = fejl_lr
    print(f'learning_rate={lr:<5} | MAE: {mae:6.1f} mio. kr. | MAPE: {mape:5.2f} % | ME: {me:6.1f} mio. kr.')

# EFTER det ydre loop: vælg bedste
tuning_df = pd.DataFrame(tuning).T
print('\n', tuning_df.round(2))

bedste_lr = tuning_df['MAPE'].idxmin()
print('\nBedste learning_rate:', bedste_lr)

# Brug resultaterne fra den bedste learning rate videre i afsnit 6 og 7
model.set_params(learning_rate=bedste_lr)                # Så logfilen i afsnit 7 viser den rigtige værdi
fejl_alle = fejl_pr_lr[bedste_lr]                        # Afsnit 6 bruger fejl_alle

# --------------------------------------------------
# 6. SAMLET PR. PROGNOSETIDSPUNKT (2022-2024)
# --------------------------------------------------

opsummering = {}                                    # Gemmer MAE, MAPE og ME for hvert prognosetidspunkt

for afskæringsmåned in cutoffs:
    sum_absolut_fejl = 0
    sum_absolut_fejl_pct = 0
    sum_fejl = 0

    for år in valYears:
        resultat = fejl_alle[(år, afskæringsmåned)]

        sum_absolut_fejl += abs(resultat['fejl'])
        sum_absolut_fejl_pct += abs(resultat['fejl_pct'])
        sum_fejl += resultat['fejl']

    antal_år = len(valYears)

    MAE = sum_absolut_fejl / antal_år / 1e6
    MAPE = sum_absolut_fejl_pct / antal_år
    ME = sum_fejl / antal_år / 1e6

    opsummering[afskæringsmåned] = {'MAE': MAE, 'MAPE': MAPE, 'ME': ME}

    print(afskæringsmåned,
          '| MAE:', round(MAE, 1), 'mio. kr.',
          '| MAPE:', round(MAPE, 2), '%',
          '| ME:', round(ME, 1), 'mio. kr.')
# --------------------------------------------------
# 7. EKSPERIMENTLOG TIL LATEX (appendix)
# --------------------------------------------------
# Hver kørsel tilføjer én blok nederst i eksperimentlog.tex i projektmappen.
 
from datetime import datetime                       # Importeres her, så afsnittet også kan køres alene
 
logfil = project_root / "eksperimentlog.tex"
 
# XGBoosts standardværdier. Kun hyperparametre, der afviger herfra, skrives i loggen
standard = {
    'booster': 'gbtree', 'objective': 'reg:squarederror', 'n_estimators': 100,
    'learning_rate': 0.3, 'max_depth': 6, 'max_leaves': 0, 'min_child_weight': 1,
    'gamma': 0, 'max_delta_step': 0, 'grow_policy': 'depthwise',
    'tree_method': 'hist',                              # Standard er 'auto', som bruger 'hist'
    'max_bin': 256, 'num_parallel_tree': 1, 'subsample': 1, 'sampling_method': 'uniform',
    'colsample_bytree': 1, 'colsample_bylevel': 1, 'colsample_bynode': 1,
    'reg_alpha': 0, 'reg_lambda': 1, 'enable_categorical': True, 'max_cat_to_onehot': 4,
    'max_cat_threshold': 64, 'missing': float('nan'), 'scale_pos_weight': 1,
    'multi_strategy': 'one_output_per_tree', 'rate_drop': 0, 'skip_drop': 0,
    'one_drop': False, 'sample_type': 'uniform', 'normalize_type': 'tree',
    'random_state': 0, 'device': 'cpu', 'verbosity': 1, 'validate_parameters': True,
}
 
 
def er_ens(a, b):
    """Samme værdi? 1 og 1.0 tæller som ens, og nan som ens med nan."""
    try:
        a, b = float(a), float(b)
        return a == b or (np.isnan(a) and np.isnan(b))
    except (TypeError, ValueError):
        return a == b
 
 
def tex(tekst):
    """LaTeX kræver \\_ i stedet for _ i almindelig tekst."""
    return str(tekst).replace('_', r'\_')
 
 
def kode(tekst):
    """Fil-, feature- og parameternavne i skrivemaskineskrift."""
    return r'\texttt{' + tex(tekst) + '}'
 
 
def tal(x, decimaler):
    """Dansk decimalkomma og rigtigt minustegn (+ 0.0 fjerner fortegnet på -0,0)."""
    s = f'{round(x, decimaler) + 0.0:.{decimaler}f}'.replace('.', ',')
    return '$-$' + s[1:] if s.startswith('-') else s
 
 
# Hyperparametre, der afviger fra standard (None = XGBoost bruger selv standardværdien)
ændrede = []
for navn, værdi in sorted(model.get_params().items()):
    if værdi is None or er_ens(værdi, standard.get(navn)):
        continue
    ændrede.append(kode(navn) + ' = ' + tex(str(værdi).replace('.', ',')))
 
tidspunkt = datetime.now().strftime('%d-%m-%Y kl. %H:%M')
 
# Ét datasæt pr. linje: "Beskrivelse: filnavn"
datalinjer = r' \newline '.join(tex(beskrivelse) + ': ' + kode(fil)
                                for beskrivelse, fil in DATAFILER.items())
 
# \raggedright + \tabularnewline giver venstrestillet tekst i den brede kolonne
blok = [
    '',
    r'\subsection*{Kørsel ' + tidspunkt + '}',
    r'\noindent',
    r'\begin{tabular}{@{}lp{0.75\textwidth}@{}}',
    r'Data & \raggedright ' + datalinjer + r' \tabularnewline',
    r'Features & \raggedright ' + ', '.join(kode(f) for f in FEATURES) + r' \tabularnewline',
    r'Hyperparametre & \raggedright ' + (', '.join(ændrede) or 'XGBoosts standardværdier')
    + r' \tabularnewline',
    r'\end{tabular}',
    '',
    r'\medskip',
    r'\noindent',
    r'\begin{tabular}{@{}lrrr@{}}',
    r'\hline',
    r'Afskæringsmåned & MAE (mio. kr.) & MAPE (\%) & ME (mio. kr.) \\',
    r'\hline',
]
for afskæringsmåned in cutoffs:
    resultat = opsummering[afskæringsmåned]
    blok.append(str(afskæringsmåned)
                + ' & ' + tal(resultat['MAE'], 1)
                + ' & ' + tal(resultat['MAPE'], 2)
                + ' & ' + tal(resultat['ME'], 1) + r' \\')
blok += [r'\hline', r'\end{tabular}', '']
 
with open(logfil, 'a', encoding='utf-8') as f:      # 'a' = tilføj nederst, overskriv ikke
    f.write('\n'.join(blok) + '\n')
 
print('Kørslen er tilføjet i', logfil)
 