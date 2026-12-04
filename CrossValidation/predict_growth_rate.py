import pandas as pd
from pathlib import Path
import xgboost as xgb
import numpy as np

# --------------------------------------------------
# 1. HENT DATA
# --------------------------------------------------
TARGET = 'vækst'                 # 'vækst' = rest_året / rest_sidste_år, 'beløb' = rest_året i kroner

# Regioner, fejlen måles på. Fejlen beregnes på deres samlede årsresultat
VAL_REGIONER = ['Region Nordjylland']
# VAL_REGIONER = ['Region Hovedstaden', 'Region Midtjylland', 'Region Nordjylland',
#                 'Region Sjælland', 'Region Syddanmark']                           # Alle regioner samlet

NAVN_PÅ_RUN = 'beløb_alle_regioner'

DATAFILER = {
    'Beløb':   'data_atc3_20261202.parquet',
    'Mængder': 'data_atc3_maengde_20261120.parquet',
}


# ================ TARGET-INDSTILLINGER (sættes manuelt) ==================
# Target: vækst = rest_året / rest_sidste_år
BRUG_MIN_BELØB = True     # True = udelad grupper med lille rest sidste år
MIN_BELØB = 1000          # kr.
BRUG_KLIP = True          # True = klip store vækstfaktorer
KLIP = 10
BRUG_VÆGT = True          # True = vægt med sidste års rest (normaliseret)



FØRSTE_TRÆNINGSÅR = 2021        # 2020 bruges kun som historik til features

# Find projektmappen P3_DVML
try:
    project_root = Path(__file__).resolve().parent.parent    # Når scriptet køres som fil
except NameError:
    project_root = Path.cwd()                                # Når koden køres interaktivt

# Indlæs data
df_tilskud = pd.read_parquet(project_root / "data" / "data_atc3_20261202.parquet")          # Tabel 1: beløb
df_mængde  = pd.read_parquet(project_root / "data" / "data_atc3_maengde_20261120.parquet")

print("================= Dataframe df.head og .tail =====================", "\n", df_tilskud.head(5), df_tilskud.tail(5), "\n", "\n")
print("================= Dataframe mængde.head og .tail =====================", "\n", df_mængde.head(5), df_mængde.tail(5), "\n", "\n")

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
                                                        


# --------------------------------------------------
# 2. FEATURES
# --------------------------------------------------
FEATURES = ['kendt_i_år', 'prisindeks']        # De kolonner modellen må bruge

serie_key = ['område', 'atc3']
pris_key = serie_key + ['mængdesalgsenhed']             # Til prisen: mængder lægges kun sammen inden for samme enhed

# ======= Brugere lag-indstillinger =======
brugere_lag = list(range(13))

brugere_features = [
    f'brugere_{n}_md_før' for n in brugere_lag
]

FEATURES = [
    'kendt_i_år',
    'prisindeks'
] + brugere_features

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

    # ======= Brugere lag-features =========
    for n in brugere_lag:
        bruger_periode = sidste_kendte_mdr - n

        brugere = (
            kendt[kendt['periode'] == bruger_periode]
            .groupby(serie_key)['brugere']
            .sum(min_count=1)
        )

        X[f'brugere_{n}_md_før'] = (
            brugere.reindex(X.index)
        )

    # ======= Prisændring (fra mængdetabellen) =========
    m_kendt = mængde[mængde['periode'] <= sidste_kendte_mdr]
    m_rest_sidste_år = m_kendt[(m_kendt['år'] == år - 1) & (m_kendt['periode'].dt.month > afskæringsmåned)]
    m_seneste = m_kendt[m_kendt['periode'] == sidste_kendte_mdr]
    kurv = m_rest_sidste_år.groupby(pris_key)[['tilskud', 'mængdesalg']].sum()
    kurv = kurv[(kurv['tilskud'] > 0) & (kurv['mængdesalg'] > 0)]
    nu = m_seneste.groupby(pris_key)[['tilskud', 'mængdesalg']].sum()
    dagens_pris = nu['tilskud'] / nu['mængdesalg'].where(nu['mængdesalg'] > 0)
    kurv['til_dagens_pris'] = kurv['mængdesalg'] * dagens_pris
    kurv = kurv.dropna(subset=['til_dagens_pris'])
    s = kurv.groupby(level=serie_key)[['til_dagens_pris', 'tilskud']].sum()
    X['prisindeks'] = (s['til_dagens_pris'] / s['tilskud']).reindex(X.index)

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

fejl_alle = {}      # Fejl på Nordjyllands årsresultat for alle 9 folds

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

        # Valideringsdata for alle regioner. Fejlen måles kun på VAL_REGION i modelloopet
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
        nul_kolonner = ['kendt_i_år', 'niveau', 'rest_sidste_år', 'kendt_i_år_minus_en', 'forrige_måned', 'rest_året']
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
    n_estimators=1000,                   # Antal boosting-runder (træer)
    learning_rate=0.03,                  # Bidrag pr. træ. Lavere (0.01-0.1) kræver flere træer, men generaliserer ofte bedre
    early_stopping_rounds=None,         # Stop når eval_set ikke forbedres i N runder. Kræver eval_set i fit()

    # Træernes struktur
    max_depth=6,                        # Maks. dybde. Højere = mere komplekse træer og større risiko for overfitting
    max_leaves=0,                       # Maks. antal blade. 0 = ingen grænse. Mest relevant med grow_policy='lossguide'
    min_child_weight=10,                 # Min. vægt i et blad (≈ antal rækker ved squarederror). Højere = mere forsigtig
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
    enable_categorical=False,            # Brug pandas category-kolonner direkte, uden one-hot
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

resultater_pr_fold = []          # Én række pr. fold: nøgletal for hele foldet
prognoser_pr_gruppe = []         # Én tabel pr. fold: prognose og facit pr. ATC3-gruppe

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

    model.fit(X_train.loc[med_i_træning, FEATURES], y.loc[med_i_træning], sample_weight=vægt)

    if TARGET == 'vækst':
        prognose_rest = model.predict(X_val[FEATURES]) * X_val['rest_sidste_år']   # Vækst × sidste års rest
    else:
        prognose_rest = pd.Series(model.predict(X_val[FEATURES]), index=X_val.index)   # Allerede i kroner

    # B. PROGNOSE FOR RESTEN AF ÅRET I KRONER
    if TARGET == 'vækst':
        prognose_rest = model.predict(X_val[FEATURES]) * X_val['rest_sidste_år']        # Vækstfaktor × sidste års rest
    else:
        prognose_rest = pd.Series(model.predict(X_val[FEATURES]), index=X_val.index)    # Allerede i kroner


    # C. FEJL PÅ ÅRSRESULTATET FOR VALIDERINGSREGIONEN
    i_region = X_val['område'].isin(VAL_REGIONER)            # True for rækker i de valgte regioner

    region_i_år = cv_tilskud[cv_tilskud['område'].isin(VAL_REGIONER) & (cv_tilskud['år'] == år)]

    # Facit hentes direkte fra data, så det ikke afhænger af, hvordan X_val og y_val er sat sammen
    region_i_år = cv_tilskud[cv_tilskud['område'].isin(VAL_REGIONER) & (cv_tilskud['år'] == år)]

    kendt_total = region_i_år.loc[region_i_år['periode'].dt.month <= afskæringsmåned, 'tilskud'].sum()   # Kendt til og med afskæringsmåned
    faktisk_år = region_i_år['tilskud'].sum()                              # Facit: faktisk forbrug i hele året

    prognose_år_model = kendt_total + prognose_rest[i_region].sum()                   # Kendt + modellens prognose for resten af året
    prognose_år_naiv = kendt_total + X_val.loc[i_region, 'rest_sidste_år'].sum()      # Kendt + resten af året som sidste år

    fejl_model = prognose_år_model - faktisk_år                            # + = for højt, − = for lavt
    fejl_naiv = prognose_år_naiv - faktisk_år

    # D. BESKRIVELSE AF TRÆNINGSDATA
    # Fordelingen af vækstfaktoren i de rækker, modellen trænes på. Kun relevant ved vækst-target
    if TARGET == 'vækst':
        vækst_træning = y_train.loc[med_i_træning, 'vækst']
    else:
        vækst_træning = pd.Series(dtype=float)                             # Tom: statistikken bliver NaN

    # E. GEM RESULTATER
    # Én række pr. fold
    resultater_pr_fold.append({
        'år': år,
        'måned': afskæringsmåned,
        'n_træning': int(med_i_træning.sum()),                             # Rækker brugt til træning
        'n_eff': vægt.sum() ** 2 / (vægt ** 2).sum() if vægt is not None else int(med_i_træning.sum()),   # Effektivt antal efter vægtning
        'n_validering': int(i_region.sum()),                                      # ATC3-grupper i regionen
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

    # Én række pr. ATC3-gruppe: til residualanalyse og figurer
    grupper_i_fold = X_val[primary_key + ['kendt_i_år', 'rest_sidste_år', 'prisindeks']].copy()
    grupper_i_fold['måned'] = afskæringsmåned
    grupper_i_fold['prognose_rest'] = np.asarray(prognose_rest)
    grupper_i_fold['faktisk_rest'] = y_val['rest_året'].values
    grupper_i_fold['residual'] = grupper_i_fold['prognose_rest'] - grupper_i_fold['faktisk_rest']   # + = for høj
    grupper_i_fold['loft'] = y_train['rest_året'].max()                                 # Højeste rest i træningen
    grupper_i_fold['uden_for'] = X_val['kendt_i_år'] > X_train['kendt_i_år'].max()      # Input større end alt i træningen
    prognoser_pr_gruppe.append(grupper_i_fold)

# --------------------------------------------------
# 6. RESULTATER
# --------------------------------------------------

# A. Pr. fold: én række pr. (år, måned)
resultater_pr_fold = pd.DataFrame(resultater_pr_fold)
print('\nResultat pr. fold')
print(resultater_pr_fold.round(2).to_string(index=False))

# B. Pr. prognosetidspunkt: gennemsnit over de tre valideringsår
# Kolonnerne navngives efter det mål, gennemsnittet giver
fejlmål_pr_fold = pd.DataFrame({
    'måned': resultater_pr_fold['måned'],
    'MAE (mio. kr.)': resultater_pr_fold['fejl_mio'].abs(),
    'MAE naiv (mio. kr.)': resultater_pr_fold['fejl_naiv_mio'].abs(),
    'MAPE (%)': resultater_pr_fold['fejl_%'].abs(),
    'MAPE naiv (%)': resultater_pr_fold['fejl_naiv_%'].abs(),
    'ME (mio. kr.)': resultater_pr_fold['fejl_mio'],
})
resultater_pr_måned = fejlmål_pr_fold.groupby('måned').mean()
print('\nResultat pr. prognosetidspunkt (gennemsnit 2022–2024)')
print(resultater_pr_måned.round(2))

# C. Pr. ATC3-gruppe: de 10 grupper med størst samlet fejl
prognoser_pr_gruppe = pd.concat(prognoser_pr_gruppe, ignore_index=True)

kun_region = prognoser_pr_gruppe[prognoser_pr_gruppe['område'].isin(VAL_REGIONER)]
residual_tabel = kun_region.pivot_table(index='atc3', columns=['år', 'måned'],values='residual', aggfunc='sum') / 1e6

største = residual_tabel.abs().sum(axis=1).nlargest(10).index
print('\nFejl pr. ATC3-gruppe (mio. kr.), + = for høj, − = for lav')
print(residual_tabel.loc[største].round(2))

# --------------------------------------------------
# 7. GEM RESULTATER I EXCEL
# --------------------------------------------------

# Kørslens indstillinger i én række, så man kan se, hvordan resultaterne er lavet
indstillinger = pd.DataFrame({
    'Target': [TARGET],
    'Features': [', '.join(FEATURES)],
    'Beløbsminimum': [MIN_BELØB if BRUG_MIN_BELØB else 'Fra'],
    'Klip': [KLIP if BRUG_KLIP else 'Fra'],
    'Vægt': [BRUG_VÆGT],
})

fil = project_root / 'resultater' / f'{NAVN_PÅ_RUN}.xlsx'
fil.parent.mkdir(exist_ok=True)       # Opret mappen 'resultater', hvis den ikke findes

with pd.ExcelWriter(fil) as excel:                      # Én Excel-fil med fire ark
    indstillinger.to_excel(excel, sheet_name='Indstillinger', index=False)
    resultater_pr_fold.to_excel(excel, sheet_name='Pr fold', index=False)
    resultater_pr_måned.to_excel(excel, sheet_name='Pr måned')
    prognoser_pr_gruppe.to_excel(excel, sheet_name='Pr gruppe', index=False)

print('Resultater gemt i', fil)