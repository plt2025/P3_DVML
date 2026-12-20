import pandas as pd
from pathlib import Path
import xgboost as xgb
import numpy as np
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone

pd.set_option('display.max_columns', None)   # vis alle kolonner
pd.set_option('display.width', 200)          # undgå linjeskift midt i tabellen

# Fejlen måles for hver region for sig. REGIONER sættes i afsnit 2, når data er indlæst
NAVN_PÅ_RUN = 'run43'

DATAFILER = {
    'Beløb':   'data_atc3_20261203.parquet',
    'Mængder': 'data_atc3_maengde_20261203.parquet',
}

TARGET = 'vækst'                 # 'vækst' = rest_året / rest_sidste_år, 'beløb' = rest_året i kroner
# ================ TARGET-INDSTILLINGER (sættes manuelt) ==================
# Target: vækst = rest_året / rest_sidste_år
BRUG_MIN_BELØB = True     # True = udelad grupper med lille rest sidste år
MIN_BELØB = 1000          # kr.
BRUG_KLIP = False          # True = klip store vækstfaktorer
KLIP = 10
BRUG_VÆGT = True          # True = vægt med sidste års rest (normaliseret)

FØRSTE_TRÆNINGSÅR = 2021        # 2020 bruges kun som historik til features

# --------------------------------------------------
# 1. HENT DATA
# --------------------------------------------------

# Find projektmappen P3_DVML
try:
    project_root = Path(__file__).resolve().parent.parent    # Når scriptet køres som fil
except NameError:
    project_root = Path.cwd()                                # Når koden køres interaktivt

# Indlæs data
df_tilskud = pd.read_parquet(project_root / "data" / "data_atc3_20261203.parquet")          # Tabel 1: beløb
df_mængde  = pd.read_parquet(project_root / "data" / "data_atc3_maengde_20261203.parquet")

#print("================= Dataframe df.head og .tail =====================", "\n", df_tilskud.head(5), df_tilskud.tail(5), "\n", "\n")
#print("================= Dataframe mængde.head og .tail =====================", "\n", df_mængde.head(5), df_mængde.tail(5), "\n", "\n")

# --------------------------------------------------
# 2. OPDEL DATA
# --------------------------------------------------
testYear = 2025                         # Året reserveres til den endelig test
validationYear = [2022, 2023, 2024]     # År der bruges som valideringsår
cutoffs = [1, 4, 7]                     # Sidste kendte måned ved hvert prognosetidspunkt
                                        # Q1 = januar, Q2 = april, Q3 = juli

cv_tilskud = df_tilskud[df_tilskud['år'] <  testYear].copy()  # Opret CV data med alle observationer før 2025
cv_mængde = df_mængde[df_mængde['år'] < testYear].copy()
test_tilskud = df_tilskud[df_tilskud['år'] == testYear].copy()     # Opret separat test data med observationer fra 2025

REGIONER = sorted(cv_tilskud['område'].unique())       # Alle regioner. Fejlen måles for hver region for sig
#REGIONER = ['Region Nordjylland']                    # Kun én region


# --------------------------------------------------
# 2. FEATURES
# --------------------------------------------------
FEATURES = ['kendt_i_år', 'prisindeks']        # De kolonner modellen må bruge

serie_key = ['område', 'atc3']
pris_key = serie_key + ['mængdesalgsenhed']             # Til prisen: mængder lægges kun sammen inden for samme enhed

# ------------------------------------------------------------------
# DEL 1: HJÆLPEFUNKTION (før 'def lav_features')
# ------------------------------------------------------------------

def mængdeindeks(mængde, perioder_nu, perioder_før, nøgle=None, gruppe=None):
    """Mængden i perioder_nu opgjort til prisen i perioder_før, divideret med tilskuddet i perioder_før.

    1,00 = samme mængde som før. Prisændringer påvirker ikke tallet.
    nøgle:  kolonnerne, prisen beregnes pr. (standard: område, ATC3 og mængdesalgsenhed)
    gruppe: det niveau, der lægges sammen til (standard: område og ATC3, altså én værdi pr. serie)
    """
    nøgle = nøgle or pris_key
    gruppe = gruppe or serie_key

    før = mængde[mængde['periode'].isin(perioder_før)].groupby(nøgle)[['tilskud', 'mængdesalg']].sum()
    før = før[(før['tilskud'] > 0) & (før['mængdesalg'] > 0)]
    mængde_nu = mængde[mængde['periode'].isin(perioder_nu)].groupby(nøgle)['mængdesalg'].sum()
    før['nu_til_før_pris'] = mængde_nu.reindex(før.index, fill_value=0) * før['tilskud'] / før['mængdesalg']

    pr_gruppe = før.groupby(level=gruppe)[['nu_til_før_pris', 'tilskud']].sum()
    return pr_gruppe['nu_til_før_pris'] / pr_gruppe['tilskud']

def lav_features(data, mængde, år, afskæringsmåned):

    # Sidste kendte måned som månedsperiode - samme format som kolonnen 'periode'
    sidste_kendte_mdr = pd.Period(year=år, month=afskæringsmåned, freq='M')

    kendt = data[data['periode'] <= sidste_kendte_mdr]          # Kun det der var kendt på tidspunktet
    i_år = kendt[kendt['år'] == år]

    X = i_år.groupby(serie_key)['tilskud'].sum().to_frame('kendt_i_år')

    # ======= Rest forrige år, samme tid =========
    sidste_år = kendt[kendt['år'] == år - 1]
    rest_sidste_år_rækker = sidste_år[sidste_år['periode'].dt.month > afskæringsmåned]   # Rækkerne (bruges også til prisen)
    rest_sidste_år_sum = rest_sidste_år_rækker.groupby(serie_key)['tilskud'].sum()           # Summen pr. serie
    X['rest_sidste_år'] = rest_sidste_år_sum.reindex(X.index, fill_value=0)              # 0, hvis ingen udgifter sidste år

    # ======= Niveau =========
    seneste_måned_tilskud = i_år[i_år['periode'] == sidste_kendte_mdr].groupby(serie_key)['tilskud'].sum()
    X['niveau'] = np.log1p(seneste_måned_tilskud.reindex(X.index, fill_value=0).clip(lower=0))

    # ======= kendte udgifter i år til og med måneden FØR cutoff =========
    minus_en = i_år[i_år['periode'] < sidste_kendte_mdr].groupby(serie_key)['tilskud'].sum()
    X['kendt_i_år_minus_en'] = minus_en.reindex(X.index, fill_value=0)

    # ======= Forrige måneds udgifter =========
    forrige = kendt[kendt['periode'] == sidste_kendte_mdr - 1].groupby(serie_key)['tilskud'].sum()
    X['forrige_måned'] = forrige.reindex(X.index, fill_value=0)

    # ======= Prisændring (fra mængdetabellen) =========
    mængde_kendte_perioder = mængde[mængde['periode'] <= sidste_kendte_mdr]
    mængde_resten_af_forrige_år = mængde_kendte_perioder[(mængde_kendte_perioder['år'] == år - 1) & (mængde_kendte_perioder['periode'].dt.month > afskæringsmåned)]
    mængde_seneste_måned = mængde_kendte_perioder[mængde_kendte_perioder['periode'] == sidste_kendte_mdr]
    indeksgrundlag = mængde_resten_af_forrige_år.groupby(pris_key)[['tilskud', 'mængdesalg']].sum()
    indeksgrundlag = indeksgrundlag[(indeksgrundlag['tilskud'] > 0) & (indeksgrundlag['mængdesalg'] > 0)]
    seneste_måned_summeret = mængde_seneste_måned.groupby(pris_key)[['tilskud', 'mængdesalg']].sum()
    tilskud_ved_aktuel_pris = seneste_måned_summeret['tilskud'] / seneste_måned_summeret['mængdesalg'].where(seneste_måned_summeret['mængdesalg'] > 0)
    indeksgrundlag['til_dagens_pris'] = indeksgrundlag['mængdesalg'] * tilskud_ved_aktuel_pris
    indeksgrundlag = indeksgrundlag.dropna(subset=['til_dagens_pris'])
    indeksgrundlag_pr_serie = indeksgrundlag.groupby(level=serie_key)[['til_dagens_pris', 'tilskud']].sum()
    X['prisindeks'] = (indeksgrundlag_pr_serie['til_dagens_pris'] / indeksgrundlag_pr_serie['tilskud']).reindex(X.index)


    # ======= Mængdevækst indtil nu: januar til afskæringsmåneden mod samme måneder sidste år =========
    perioder_i_år = pd.period_range(f'{år}-01', sidste_kendte_mdr, freq='M')
    X['mængdevækst_i_år'] = mængdeindeks(mængde_kendte_perioder, perioder_i_år, perioder_i_år - 12).reindex(X.index)

    # ======= Mængdevækst de seneste 3 måneder mod samme måneder sidste år =========
    # Ved afskæringsmåned 1 går perioden over årsskiftet (november, december og januar)
    perioder_3m = pd.period_range(end=sidste_kendte_mdr, periods=3, freq='M')
    if (perioder_3m - 12).min() >= mængde['periode'].min():
        X['mængdevækst_3m'] = mængdeindeks(mængde_kendte_perioder, perioder_3m, perioder_3m - 12).reindex(X.index)
    else:
        X['mængdevækst_3m'] = np.nan        # Sidste års måneder findes ikke i data (gælder kun 2021, januar)



    # ======= Mængdevækst de seneste 3 måneder, alle regioner samlet =========
    # Samme ATC3-gruppe på landsplan. Mindre støj end den enkelte region, og alle regioner er kendt på samme tid
    if (perioder_3m - 12).min() >= mængde['periode'].min():
        mængde_national = mængde_kendte_perioder.groupby(['atc3', 'mængdesalgsenhed', 'periode'], as_index=False)[['tilskud', 'mængdesalg']].sum()
        national = mængdeindeks(mængde_national, perioder_3m, perioder_3m - 12,
                                nøgle=['atc3', 'mængdesalgsenhed'], gruppe='atc3')
        X['mængdevækst_3m_national'] = X.index.get_level_values('atc3').map(national)
    else:
        X['mængdevækst_3m_national'] = np.nan        # Forrige års måneder findes ikke i data (gælder kun 2021, januar)

    # ======= Antal brugere: sidste kendte måned, lag 1 og lag 2 =========
    for n, navn in [(0, 'brugere_lag0'), (1, 'brugere_lag1'), (2, 'brugere_lag2')]:
        b = kendt[kendt['periode'] == sidste_kendte_mdr - n].groupby(serie_key)['brugere_sum'].sum()
        X[navn] = b.reindex(X.index, fill_value=0)
    
    # ======= Tilskud: sidste kendte måned, lag 1 og lag 2 =========
    for n, navn in [(0, 'tilskud_lag0'), (1, 'tilskud_lag1'), (2, 'tilskud_lag2')]:
        b = kendt[kendt['periode'] == sidste_kendte_mdr - n].groupby(serie_key)['tilskud'].sum()
        X[navn] = b.reindex(X.index, fill_value=0)
    
    X['år'] = år
    return X.reset_index()


# --------------------------------------------------
# 4. GENNEMFØR TIDSBASERET CROSS-VALIDATION
# --------------------------------------------------

# Create Dictironaries til at gemme alle 9 datasplit

X_train_alle = {}                   # Features til træning
y_train_alle = {}                   # Målvariable til træning
X_val_alle = {}                     # Features yil validering
y_val_alle = {}                     # Faktiske målvariable til validering

# A. GENNEMGÅ VALIDERINGSÅR OG PROGNOSETIDSPUNKTER

primary_key = ['område', 'atc3', 'år']   # Alle observationer med samme region, ATC3-gruppe og år samles.

for år in validationYear:                             # 2022, 2023, 2024
    for afskæringsmåned in cutoffs:             # Januar, april og juli

        # Sidste kendte måned som månedsperiode - samme format som kolonnen 'periode'
        sidste_kendte_mdr = pd.Period(year=år, month=afskæringsmåned, freq='M')

        # Kun observationer, som er kendte på tidspunktet
        kendt = cv_tilskud[cv_tilskud['periode'] <= sidste_kendte_mdr]

        # Ukendte måneder i valideringsåret (facit)
        skjult = cv_tilskud[
            (cv_tilskud['år'] == år) &
            (cv_tilskud['periode'] > sidste_kendte_mdr)
        ]


        # --------------------------------------------------
        # B. KONSTRUER TRÆNINGSDATA
        # --------------------------------------------------

        # Kun afsluttede år fra 2021 og frem
        # 2020 reserveres som historik til lag-features
        afsluttede_år = kendt[
            (kendt['år'] >= FØRSTE_TRÆNINGSÅR) &
            (kendt['år'] < år)         # Træningsdata inderholder observationer fra alle regioner
        ]

        # X_train:
        X_train = pd.concat([lav_features(kendt, cv_mængde, træningsår, afskæringsmåned)
            for træningsår in range(FØRSTE_TRÆNINGSÅR, år)]).sort_values(primary_key, ignore_index=True)

        # y_train: udgifter efter afskæringsmåned
        y_train = (
            afsluttede_år[
                afsluttede_år['periode'].dt.month > afskæringsmåned
            ]
            .groupby(primary_key)['tilskud']
            .sum()
            .reset_index(name='rest_året')
        )

        # Match X_train og y_train på region, ATC3 og år
        train_samlet = X_train.merge(y_train, on=primary_key, how='left')         # var 'inner'
        train_samlet['rest_året'] = train_samlet['rest_året'].fillna(0)

        # Nyt target: vækst ift. forrige år
        train_samlet['vækst'] = train_samlet['rest_året'] / train_samlet['rest_sidste_år']
        if BRUG_KLIP:
            train_samlet['vækst'] = train_samlet['vækst'].clip(upper=KLIP)

        # Adskil features og målvariabel
        X_train = train_samlet.drop(columns=['rest_året','vækst'])
        y_train = train_samlet[primary_key + ['vækst', 'rest_året']]

        # Gem træningsdata for det aktuelle fold
        X_train_alle[(år, afskæringsmåned)] = X_train
        y_train_alle[(år, afskæringsmåned)] = y_train

        # --------------------------------------------------
        # C. KONSTRUER VALIDERINGSDATA
        # --------------------------------------------------

        # Valideringsdata for alle regioner. Fejlen måles for hver region for sig i modelløkken
        X_val = lav_features(kendt, cv_mængde, år, afskæringsmåned)
        val_skjult = skjult

        # y_val: faktisk sum af de ukendte måneder
        y_val = (
            val_skjult.groupby(primary_key)['tilskud']
            .sum()
            .reset_index(name='rest_året')
        )

        # Match features og målvariable på ATC3
        val_samlet = X_val.merge(y_val, on=primary_key, how='outer')
        nul_kolonner = ['kendt_i_år', 'niveau', 'rest_sidste_år', 'kendt_i_år_minus_en', 'brugere_lag0','brugere_lag1', 'brugere_lag2', 'forrige_måned', 'rest_året', 'tilskud_lag0', 'tilskud_lag1', 'tilskud_lag2']
        val_samlet[nul_kolonner] = val_samlet[nul_kolonner].fillna(0)                        # var .fillna(0) på alle kolonner

        # Adskil features og målvariabel
        X_val = val_samlet.drop(columns='rest_året')
        y_val = val_samlet[primary_key + ['rest_året']]

        # Gem valideringsdata
        X_val_alle[(år, afskæringsmåned)] = X_val
        y_val_alle[(år, afskæringsmåned)] = y_val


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
    n_estimators=2000,                   # Antal boosting-runder (træer)
    learning_rate=0.05,                 # Bidrag pr. træ. Lavere (0.01-0.1) kræver flere træer, men generaliserer ofte bedre
    early_stopping_rounds=None,         # Stop når eval_set ikke forbedres i N runder. Kræver eval_set i fit()

    # Træernes struktur
    max_depth=6,                        # Maks. dybde. Højere = mere komplekse træer og større risiko for overfitting
    max_leaves=0,                       # Maks. antal blade. 0 = ingen grænse. Mest relevant med grow_policy='lossguide'
    min_child_weight=1,                 # Min. vægt i et blad (≈ antal rækker ved squarederror). Højere = mere forsigtig
    gamma=0,                            # Min. tabsreduktion for at splitte (alias min_split_loss). Højere = færre splits
    max_delta_step=0,                   # Loft over bladværdiernes størrelse. 0 = intet loft
    grow_policy='depthwise',            # 'depthwise' = niveau for niveau, 'lossguide' = bedste split først
    tree_method='exact',                 # Split-søgning: 'hist', 'approx' eller 'exact'
    max_bin=2048,                        # Bins pr. feature i histogrammet. Flere = finere splits, men langsommere
    num_parallel_tree=1,                # Træer pr. runde. >1 giver en boosted random forest

    # Stikprøvetagning
    subsample=1,                        # Andel af rækker pr. træ. <1 mindsker overfitting
    sampling_method='uniform',          # 'uniform' eller 'gradient_based' (kun GPU)
    colsample_bytree=1,                 # Andel af features pr. træ
    colsample_bylevel=1,                # Andel af features pr. niveau (af dem, der er valgt til træet)
    colsample_bynode=1,                 # Andel af features pr. split (af dem, der er valgt til niveauet)

    # Regularisering
    reg_alpha=0,                        # L1 på bladværdier. Kan presse svage blade helt mod 0
    reg_lambda=0.1,                       # L2 på bladværdier. Højere = mindre og mere stabile bladværdier

    # Begrænsninger og feature-styring
    monotone_constraints=None,          # Tving retning pr. feature: 1 stigende, -1 faldende, 0 fri. Fx {'alder': 1}
    interaction_constraints=None,       # Hvilke features må indgå sammen i samme gren, fx [['a', 'b'], ['c']]
    feature_weights=None,               # Vægte for hvor ofte hver feature udtrækkes ved colsample_*
    feature_types=None,                 # Featuretyper: 'q' numerisk, 'c' kategorisk. None = læses fra data

    # Kategoriske features og manglende værdier
    enable_categorical=False,            # Brug pandas category-kolonner direkte, uden one-hot
    max_cat_to_onehot=4,                # Features med færre kategorier end dette splittes med one-hot
    max_cat_threshold=64,               # Maks. antal kategorier i ét split
    missing=float('nan'),               # Værdien der tolkes som manglende. Modellen lærer selv hvilken vej den sendes

    # Kun relevant ved klassifikation eller flere targets
    scale_pos_weight=1,                 # Vægt for den positive klasse. Lad den stå ved regression
    multi_strategy='one_output_per_tree',  # Ved flere targets: 'one_output_per_tree' eller 'multi_output_tree'

    # Dropout af træer (afløser booster='dart', som er udfaset). Slået fra, når rate_drop=0
    #rate_drop=0.0,                      # Andel af tidligere træer, der droppes pr. runde
    #skip_drop=0.0,                      # Sandsynlighed for at springe dropout over i en runde
    #one_drop=False,                     # True = drop altid mindst ét træ pr. runde
    #sample_type='uniform',              # Hvordan træer vælges til dropout: 'uniform' eller 'weighted'
    #normalize_type='tree',              # Hvordan nye træer vægtes efter dropout: 'tree' eller 'forest'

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

resultater_pr_fold_region = []   # Én række pr. fold og region: nøgletal for regionens årsresultat
prognoser_pr_gruppe = []         # Én tabel pr. fold: prognose og facit pr. ATC3-gruppe
træning_pr_fold = []



BRUG_TUNING = False  # True = grid search, False = manuelle parametre


# Indsættelse kode til hyperparameter tuning
model_base = model # Copy af model

#Hyperparameter tuning på disse parametre
param_grid = {
    'gamma': [0, 0.1, 0.5, 1], # Høj værdi straffer antallet af blade
    'reg_lambda': [0, 0.1, 0.5, 1], #  Høj værdi straffer blad-vægtene ud fra deres kvadrerede størrelse (hjælper med at reducere overfitting)
    'learning_rate': [0.01, 0.05, 0.1, 0.2], # Læringsraten > 0
    'n_estimators': [1000, 2000, 3000, 4000], # Antal træer
    'max_depth': [3, 4, 5, 6] # Maks trædybde
}


def lav_træning(X_train, y_train):
    if BRUG_MIN_BELØB: # True
        mindste_beløb = MIN_BELØB  # Mindste beløb er 1000 kr.
    else:
        mindste_beløb = 0 # Mindste beløb er 0 kr.
    med = X_train['rest_sidste_år'] > mindste_beløb # Træner kun på tidsrækker, som har et rest_sidste_år større end mindste_beløb
    vægt = None
    if BRUG_VÆGT: # True
        b = X_train.loc[med, 'rest_sidste_år'] # Rækker i 'rest_sidste_år', som er større end mindste beløb er i X_train.
        vægt = b / b.mean() # Vægten er 'rest_sidste_år' / gns af 'rest_sidste_år'
    y = y_train['vækst'] if TARGET == 'vækst' else y_train['rest_året'] # Vælger vækst som target
    return med, y, vægt # return rækker som er med i X_train, y_train og vægt

bedste_params = {c: {} for c in cutoffs}  # {afskæringsmåned: bedste parametre}

if BRUG_TUNING:
    for c in cutoffs:    # {afskæringsmåned: bedste parametre}
        scores = [] # liste for scoren for hver parameterkombination
        for params in ParameterGrid(param_grid): # For hver kombination af parametre fra param_grid
            fejl_pr_år = [] # liste for fejlene for én parameterkombination
            for years in validationYear:
                # Definere træningsdata og valideringsdata for et fold
                X_tr, y_tr = X_train_alle[(years, c)], y_train_alle[(years, c)]
                X_va = X_val_alle[(years, c)]

                # function returnerer med, y, vægt
                med, y, vægt = lav_træning(X_tr, y_tr)
                m = clone(model_base).set_params(**params) # clone(model_base) er copy af model_base. set_params sætter hyperparametre på kopien.
                m.fit(X_tr.loc[med, FEATURES], y.loc[med], sample_weight=vægt) # træner modellen

                if TARGET == 'vækst':
                    p_rest = m.predict(X_va[FEATURES]) * X_va['rest_sidste_år']
                else:
                    p_rest = m.predict(X_va[FEATURES])

                # Fejl på årsniveau pr. region (samme mål som i resultater)
                for region in REGIONER:
                    i_reg = (X_va['område'] == region).values # Boolsk maske, der udvælger valideringsrækkerne for den aktuelle region
                    region_i_år = cv_tilskud[(cv_tilskud['område'] == region) & (cv_tilskud['år'] == years)] # Faktiske tilskud for regionen i det valgte år
                    kendt_total = region_i_år.loc[region_i_år['periode'].dt.month <= c, 'tilskud'].sum() # Summen af de kendte måneder
                    faktisk = region_i_år['tilskud'].sum() # Faktiske samlede tilskud for hele året
                    prog = kendt_total + np.asarray(p_rest)[i_reg].sum() # kendte + modellens forudsigelse af resten af året
                    fejl_pr_år.append((faktisk - prog) ** 2) # Gem kvadreret fejl (prognose minus facit) for denne region og dette år
            scores.append((np.sqrt(np.mean(fejl_pr_år)), params)) # for hvert år der valideres, tilføj gennemsnitet af fejl pr. år og hyperparametre

        bedste_rmse, bedste = min(scores, key=lambda s: s[0])
        bedste_params[c] = bedste
        print(f"Cutoff {c}: bedste parametre {bedste} (RMSE {bedste_rmse/1e6:.2f} mio. kr.)")

    else:
        print("Hyperparametertuning deaktiveret. Manuelle parametre anvendes.")


for (år, afskæringsmåned) in X_train_alle:              # Alle 9 folds
    X_train = X_train_alle[(år, afskæringsmåned)]
    y_train = y_train_alle[(år, afskæringsmåned)]
    X_val = X_val_alle[(år, afskæringsmåned)]
    y_val = y_val_alle[(år, afskæringsmåned)]

    # Kontrol: Modellen parrer X og y efter rækkenummer, ikke efter ATC3-navn.
    # Derfor skal række 1 i X og række 1 i y handle om samme område, ATC3-gruppe og år osv.
    # .equals() sammenligner nøglekolonnerne. Er de ikke ens, stopper assert scriptet med en fejl
    assert X_train[primary_key].equals(y_train[primary_key])
    assert X_val[primary_key].equals(y_val[primary_key])

        # A. TRÆN MODELLEN
    vægt = None                                              # Standard: alle rækker tæller lige meget

    if TARGET == 'vækst':
        # Vækstfaktoren kan kun beregnes, når gruppen havde udgifter i samme måneder sidste år.
        # Med beløbsminimum udelades også små grupper, fordi deres vækstfaktor svinger meget
        if BRUG_MIN_BELØB:
            mindste_beløb = MIN_BELØB
        else:
            mindste_beløb = 0
        med_i_træning = X_train['rest_sidste_år'] > mindste_beløb

        # Vægt: store grupper tæller mest. Skaleres, så en gennemsnitlig gruppe vejer 1
        if BRUG_VÆGT:
            sidste_års_beløb = X_train.loc[med_i_træning, 'rest_sidste_år']
            vægt = sidste_års_beløb / sidste_års_beløb.mean()

        y = y_train['vækst']

    else:
        med_i_træning = pd.Series(True, index=X_train.index)    # Alle rækker bruges
        y = y_train['rest_året']

    model = clone(model_base).set_params(**bedste_params[afskæringsmåned]) # indkommenteres, hvis hyperparameter tuning laves
    model.fit(X_train.loc[med_i_træning, FEATURES], y.loc[med_i_træning], sample_weight=vægt)

    # B. PROGNOSE FOR RESTEN AF ÅRET I KRONER (alle regioner)
    if TARGET == 'vækst':
        prognose_rest = model.predict(X_val[FEATURES]) * X_val['rest_sidste_år']        # Vækstfaktor × sidste års rest
    else:
        prognose_rest = pd.Series(model.predict(X_val[FEATURES]), index=X_val.index)    # Allerede i kroner

    # C. BESKRIVELSE AF TRÆNINGSDATA (den samme for alle regioner i foldet)
    # Fordelingen af vækstfaktoren i de rækker, modellen trænes på. Kun relevant ved vækst-target
    if TARGET == 'vækst':
        vækst_træning = y_train.loc[med_i_træning, 'vækst']
    else:
        vækst_træning = pd.Series(dtype=float)                             # Tom: statistikken bliver NaN

    if vægt is not None:
        n_eff = vægt.sum() ** 2 / (vægt ** 2).sum()                        # Effektivt antal rækker efter vægtning
    else:
        n_eff = int(med_i_træning.sum())

    # D. FEJL PÅ ÅRSRESULTATET: ÉN GANG PR. REGION
    for region in REGIONER:
        i_region = X_val['område'] == region                               # True for rækker i regionen

        # Facit hentes direkte fra data, så det ikke afhænger af, hvordan X_val og y_val er sat sammen
        region_i_år = cv_tilskud[(cv_tilskud['område'] == region) & (cv_tilskud['år'] == år)]

        kendt_total = region_i_år.loc[region_i_år['periode'].dt.month <= afskæringsmåned, 'tilskud'].sum()   # Kendt til og med afskæringsmåned
        faktisk_år = region_i_år['tilskud'].sum()                          # Facit: faktisk forbrug i hele året

        prognose_år_model = kendt_total + prognose_rest[i_region].sum()                   # Kendt + modellens prognose for resten af året
        prognose_år_naiv = kendt_total + X_val.loc[i_region, 'rest_sidste_år'].sum()      # Kendt + resten af året som sidste år

        fejl_model = faktisk_år - prognose_år_model                     # - = for højt, + = for lavt
        fejl_naiv = faktisk_år - prognose_år_naiv

        # Kontrol: årsprognosen skal være i samme størrelsesorden som facit
        assert 0.5 < faktisk_år / prognose_år_model < 2, f'Urealistisk årsprognose: {region}, {år}, {afskæringsmåned}'

        resultater_pr_fold_region.append({
            'område': region,
            'år': år,
            'måned': afskæringsmåned,
            'n_træning': int(med_i_træning.sum()),                         # Rækker brugt til træning (alle regioner)
            'n_eff': n_eff,
            'n_validering': int(i_region.sum()),                           # ATC3-grupper i regionen
            'andel_nye_%': (X_val.loc[i_region, 'rest_sidste_år'] == 0).mean() * 100,
            'andel_klippet_%': (vækst_træning >= KLIP).mean() * 100 if BRUG_KLIP else 0,
            'vækst_min': vækst_træning.min(),
            'vækst_median': vækst_træning.median(),
            'vækst_gns': vækst_træning.mean(),
            'vækst_maks': vækst_træning.max(),
            'faktisk_mio': faktisk_år / 1e6,
            'prognose_mio': prognose_år_model / 1e6,
            'fejl_mio': fejl_model / 1e6,
            'fejl_%': fejl_model / faktisk_år * 100,
            'fejl_naiv_mio': fejl_naiv / 1e6,
            'fejl_naiv_%': fejl_naiv / faktisk_år * 100,
        })

    # E. ÉN RÆKKE PR. SERIE (alle regioner): til residualanalyse og figurer
    # Alle features, der findes i X_val, kommer med. Features, der ikke er dannet, springes over
    feature_kolonner = ['kendt_i_år', 'rest_sidste_år', 'prisindeks', 'vækst_i_år',
                        'mængdevækst_i_år', 'mængdevækst_3m', 'mængdevækst_3m_national']
    eksport = list(dict.fromkeys(primary_key + [k for k in feature_kolonner + FEATURES if k in X_val.columns]))   # dict.fromkeys fjerner dubletter

    serier_i_fold = X_val[eksport].copy()
    serier_i_fold['måned'] = afskæringsmåned
    serier_i_fold['prognose_rest'] = np.asarray(prognose_rest)
    serier_i_fold['faktisk_rest'] = y_val['rest_året'].values
    serier_i_fold['residual'] =  serier_i_fold['faktisk_rest'] - serier_i_fold['prognose_rest']  # - = for høj
    serier_i_fold['loft'] = y_train['rest_året'].max()                                 # Højeste rest i træningen
    serier_i_fold['uden_for'] = X_val['kendt_i_år'] > X_train['kendt_i_år'].max()      # Input større end alt i træningen
    prognoser_pr_gruppe.append(serier_i_fold)

    # F. TRÆNINGSRÆKKER: til beskrivelse af træningsdata i analysescriptet
    træning_i_fold = X_train[eksport].copy()                          # Samme kolonner som valideringen
    træning_i_fold['val_år'] = år                                     # Hvilket fold rækkerne hører til
    træning_i_fold['måned'] = afskæringsmåned
    træning_i_fold['rest_året'] = y_train['rest_året'].values         # Uklippet, så rå vækst kan beregnes
    træning_i_fold['med_i_træning'] = med_i_træning.values            # False = udeladt af beløbsminimum
    træning_pr_fold.append(træning_i_fold)

# --------------------------------------------------
# 6. RESULTATER
# --------------------------------------------------

# A. Pr. fold og region: én række pr. (region, år, måned)
resultater_pr_fold_region = pd.DataFrame(resultater_pr_fold_region)
print('\nResultat pr. fold og region')
print(resultater_pr_fold_region[['område', 'år', 'måned', 'faktisk_mio', 'prognose_mio',
                                 'fejl_mio', 'fejl_%', 'fejl_naiv_mio', 'fejl_naiv_%']].round(2).to_string(index=False))

# B. Fejlmål
fejlmål = pd.DataFrame({
    'område': resultater_pr_fold_region['område'],
    'måned': resultater_pr_fold_region['måned'],
    'MAE (mio. kr.)': resultater_pr_fold_region['fejl_mio'].abs(),
    'MAE naiv (mio. kr.)': resultater_pr_fold_region['fejl_naiv_mio'].abs(),
    'RMSE (mio. kr.)': resultater_pr_fold_region['fejl_mio'] ** 2,
    'RMSE naiv (mio. kr.)': resultater_pr_fold_region['fejl_naiv_mio'] ** 2,
    'MAPE (%)': resultater_pr_fold_region['fejl_%'].abs(),
    'MAPE naiv (%)': resultater_pr_fold_region['fejl_naiv_%'].abs(),
    'ME (mio. kr.)': resultater_pr_fold_region['fejl_mio'],
})

# Pr. region og prognosetidspunkt
resultater_pr_region_måned = fejlmål.groupby(['område', 'måned']).mean()

resultater_pr_region_måned['RMSE (mio. kr.)'] = np.sqrt(
    resultater_pr_region_måned['RMSE (mio. kr.)']
)
resultater_pr_region_måned['RMSE naiv (mio. kr.)'] = np.sqrt(
    resultater_pr_region_måned['RMSE naiv (mio. kr.)']
)

print('\nResultat pr. region og prognosetidspunkt (gennemsnit 2022–2024)')
print(resultater_pr_region_måned.round(2))

# Pr. prognosetidspunkt: gennemsnit over alle regioner og år
resultater_pr_måned = fejlmål.drop(columns='område').groupby('måned').mean()

resultater_pr_måned['RMSE (mio. kr.)'] = np.sqrt(
    resultater_pr_måned['RMSE (mio. kr.)']
)
resultater_pr_måned['RMSE naiv (mio. kr.)'] = np.sqrt(
    resultater_pr_måned['RMSE naiv (mio. kr.)']
)

print('\nResultat pr. prognosetidspunkt (gennemsnit over regioner og 2022–2024)')
print(resultater_pr_måned.round(2))

# C. Pr. region og ATC3-gruppe: de 10 kombinationer med størst samlet fejl
prognoser_pr_gruppe = pd.concat(prognoser_pr_gruppe, ignore_index=True)
residual_tabel = prognoser_pr_gruppe.pivot_table(index=['område', 'atc3'], columns=['år', 'måned'], values='residual', aggfunc='sum') / 1e6
største = residual_tabel.abs().sum(axis=1).nlargest(10).index
print('\nFejl pr. region og ATC3-gruppe (mio. kr.), + = for lav, − = for høj')
print(residual_tabel.loc[største].round(2))

træning_pr_fold = pd.concat(træning_pr_fold, ignore_index=True)

# --------------------------------------------------
# 7. GEM RESULTATER I EXCEL
# --------------------------------------------------

# Kørslens indstillinger i én række, så man kan se, hvordan resultaterne er lavet
params = model.get_params()                     # Alle modellens hyperparametre som en ordbog

indstillinger = pd.DataFrame({
    'Data': [', '.join(DATAFILER.values())],
    'Target': [TARGET],
    'Features': [', '.join(FEATURES)],
    'Beløbsminimum': [MIN_BELØB if BRUG_MIN_BELØB else 'Fra'],
    'Klip': [KLIP if BRUG_KLIP else 'Fra'],
    'Vægt': [BRUG_VÆGT],
    'Regioner': [', '.join(REGIONER)],

    # Tabsfunktion og søgemetode
    'objective': [params['objective']],
    'tree_method': [params['tree_method']],
    'grow_policy': [params['grow_policy']],
    'max_bin': [params['max_bin']],                       # Kun relevant ved 'hist' og 'approx'

    # Antal træer og læringsrate
    'n_estimators': [params['n_estimators']],
    'learning_rate': [params['learning_rate']],

    # Træernes størrelse
    'max_depth': [params['max_depth']],
    'max_leaves': [params['max_leaves']],
    'min_child_weight': [params['min_child_weight']],
    'gamma': [params['gamma']],
    'max_delta_step': [params['max_delta_step']],

    # Stikprøvetagning
    'subsample': [params['subsample']],
    'colsample_bytree': [params['colsample_bytree']],
    'colsample_bylevel': [params['colsample_bylevel']],
    'colsample_bynode': [params['colsample_bynode']],

    # Regularisering
    'reg_alpha': [params['reg_alpha']],
    'reg_lambda': [params['reg_lambda']],

    # Begrænsninger. str(), fordi Excel ikke kan gemme en ordbog eller liste i en celle
    'monotone_constraints': [str(params['monotone_constraints'])],
    'interaction_constraints': [str(params['interaction_constraints'])],

    'random_state': [params['random_state']],
})

indstillinger = indstillinger.T.reset_index()
indstillinger.columns = ['Indstilling', 'Værdi']
indstillinger['Værdi'] = indstillinger['Værdi'].astype(str)

fil = project_root / 'resultater' / f'{NAVN_PÅ_RUN}.xlsx'
fil.parent.mkdir(exist_ok=True)       # Opret mappen 'resultater', hvis den ikke findes

with pd.ExcelWriter(fil) as excel:                      # Én Excel-fil med fem ark
    indstillinger.to_excel(excel, sheet_name='Indstillinger', index=False)
    resultater_pr_fold_region.to_excel(excel, sheet_name='Pr fold og region', index=False)
    resultater_pr_region_måned.to_excel(excel, sheet_name='Pr region og måned')
    resultater_pr_måned.to_excel(excel, sheet_name='Pr måned')
    prognoser_pr_gruppe.to_excel(excel, sheet_name='Pr gruppe', index=False)
    træning_pr_fold.to_excel(excel, sheet_name='Træning', index=False)

print('Resultater gemt i', fil)

# Afprøv færdige model på testdata (2025)

# Data til og med 2025. Cutoff-filteret i løkken afgør, hvad der er kendt
fuld_tilskud = df_tilskud[df_tilskud['år'] <= testYear].copy()
fuld_mængde  = df_mængde[df_mængde['år'] <= testYear].copy()

test_resultater = []
test_prognoser = []

for afskæringsmåned in cutoffs:
    sidste_kendte_mdr = pd.Period(year=testYear, month=afskæringsmåned, freq='M')
    kendt = fuld_tilskud[fuld_tilskud['periode'] <= sidste_kendte_mdr]

    # ---------- TRÆNING: 2021-2024 ----------
    afsluttede_år = kendt[(kendt['år'] >= FØRSTE_TRÆNINGSÅR) & (kendt['år'] < testYear)]

    X_train = pd.concat([
        lav_features(kendt, fuld_mængde, træningsår, afskæringsmåned)
        for træningsår in range(FØRSTE_TRÆNINGSÅR, testYear)
    ]).sort_values(primary_key, ignore_index=True)

    y_train = (afsluttede_år[afsluttede_år['periode'].dt.month > afskæringsmåned]
               .groupby(primary_key)['tilskud'].sum().reset_index(name='rest_året'))

    train_samlet = X_train.merge(y_train, on=primary_key, how='left')
    train_samlet['rest_året'] = train_samlet['rest_året'].fillna(0)
    train_samlet['vækst'] = train_samlet['rest_året'] / train_samlet['rest_sidste_år']
    if BRUG_KLIP:
        train_samlet['vækst'] = train_samlet['vækst'].clip(upper=KLIP)

    X_train = train_samlet.drop(columns=['rest_året', 'vækst'])
    y_train = train_samlet[primary_key + ['vækst', 'rest_året']]

    # ---------- TEST: 2025 ----------
    skjult = fuld_tilskud[(fuld_tilskud['år'] == testYear) &
                          (fuld_tilskud['periode'] > sidste_kendte_mdr)]
    X_test = lav_features(kendt, fuld_mængde, testYear, afskæringsmåned)
    y_test = skjult.groupby(primary_key)['tilskud'].sum().reset_index(name='rest_året')

    test_samlet = X_test.merge(y_test, on=primary_key, how='outer')
    nul_kolonner = ['kendt_i_år', 'niveau', 'rest_sidste_år', 'kendt_i_år_minus_en',
                    'forrige_måned', 'rest_året']
    test_samlet[nul_kolonner] = test_samlet[nul_kolonner].fillna(0) # indsætter 0 ved NaN i kolonnerne
    X_test = test_samlet.drop(columns='rest_året')
    y_test = test_samlet[primary_key + ['rest_året']]

    assert X_train[primary_key].equals(y_train[primary_key])
    assert X_test[primary_key].equals(y_test[primary_key])

    # ---------- FIT (samme som i CV) ----------
    mindste_beløb = MIN_BELØB if BRUG_MIN_BELØB else 0
    med_i_træning = X_train['rest_sidste_år'] > mindste_beløb
    vægt = None
    if BRUG_VÆGT:
        b = X_train.loc[med_i_træning, 'rest_sidste_år']
        vægt = b / b.mean()

    model_test = clone(model_base).set_params(**bedste_params[afskæringsmåned])    # utrænet model tunede hyperparametre
    model_test.fit(X_train.loc[med_i_træning, FEATURES],
                   y_train.loc[med_i_træning, 'vækst'],
                   sample_weight=vægt)

    prognose_rest = model_test.predict(X_test[FEATURES]) * X_test['rest_sidste_år']

    # ---------- FEJL PR. REGION ----------
    for region in REGIONER:
        i_region = X_test['område'] == region
        region_i_år = fuld_tilskud[(fuld_tilskud['område'] == region) & (fuld_tilskud['år'] == testYear)]
        kendt_total = region_i_år.loc[region_i_år['periode'].dt.month <= afskæringsmåned, 'tilskud'].sum()
        faktisk_år = region_i_år['tilskud'].sum()

        prognose_model = kendt_total + prognose_rest[i_region].sum()
        prognose_naiv = kendt_total + X_test.loc[i_region, 'rest_sidste_år'].sum()

        test_resultater.append({
            'område': region, 'år': testYear, 'måned': afskæringsmåned,
            'faktisk_mio': faktisk_år / 1e6,
            'prognose_mio': prognose_model / 1e6,
            'fejl_mio': (faktisk_år - prognose_model) / 1e6,
            'fejl_%': (faktisk_år -prognose_model) / faktisk_år * 100,
            'fejl_naiv_mio': (faktisk_år- prognose_naiv) / 1e6,
            'fejl_naiv_%': (faktisk_år - prognose_naiv) / faktisk_år * 100,
        })

    tmp = X_test[primary_key].copy()
    tmp['måned'] = afskæringsmåned
    tmp['prognose_rest'] = np.asarray(prognose_rest)
    tmp['faktisk_rest'] = y_test['rest_året'].values
    tmp['residual'] = tmp['faktisk_rest'] - tmp['prognose_rest']
    test_prognoser.append(tmp)

test_resultater = pd.DataFrame(test_resultater)
test_prognoser = pd.concat(test_prognoser, ignore_index=True)


# TEST 2025 – FAKTISK VS. FORUDSAGT - REGION NORDJYLLAND
test_nordjylland = test_resultater[
    test_resultater['område'] == 'Region Nordjylland'
].copy()

# Beregn naiv prognose ud fra faktisk værdi og naiv fejl
test_nordjylland['naiv_mio'] = (
    test_nordjylland['faktisk_mio']
    - test_nordjylland['fejl_naiv_mio']         # 'fejl_naiv_mio': (faktisk_år - prognose_naiv) / 1e6
)

test_sammenligning = test_nordjylland[
    ['måned', 'faktisk_mio', 'prognose_mio', 'naiv_mio']
].rename(columns={
    'måned': 'Prognosetidspunkt',
    'faktisk_mio': 'Faktisk (mio. kr.)',
    'prognose_mio': 'XGBoost (mio. kr.)',
    'naiv_mio': 'Naiv (mio. kr.)'
})

print("\nTEST 2025 – REGION NORDJYLLAND")
print(test_sammenligning.round(2).to_string(index=False))

# EVALUERINGSMÅL REGION NORDJYLLAND – TEST 2025
faktisk = test_nordjylland['faktisk_mio']

# Fejl for XGBoost
fejl_xgb = test_nordjylland['fejl_mio']

# Fejl for baseline (naiv prognose)
fejl_naiv = test_nordjylland['fejl_naiv_mio']

# Beregn evalueringsmål for begge prognoser
test_evalueringsmål = pd.DataFrame({
    'Evalueringsmål': [
        'MAE (mio. kr.)',
        'RMSE (mio. kr.)',
        'ME (mio. kr.)',
        'MAPE (%)'
    ],
    'XGBoost': [
        fejl_xgb.abs().mean(),
        np.sqrt((fejl_xgb ** 2).mean()),
        fejl_xgb.mean(),
        (fejl_xgb.abs() / faktisk).mean() * 100
    ],
    'Baseline (naiv)': [
        fejl_naiv.abs().mean(),
        np.sqrt((fejl_naiv ** 2).mean()),
        fejl_naiv.mean(),
        (fejl_naiv.abs() / faktisk).mean() * 100
    ]
})

print('\nEVALUERINGSMÅL – TEST 2025, REGION NORDJYLLAND')
print(test_evalueringsmål.round(2).to_string(index=False))

# relative RMSE
relRMSE = (
    np.sqrt((fejl_xgb ** 2).mean()) /
    np.sqrt((fejl_naiv ** 2).mean())
)
print(f'\nrelRMSE: {relRMSE:.3f}')
