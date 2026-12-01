import pandas as pd
from pathlib import Path
import xgboost as xgb

# --------------------------------------------------
# 1. HENT DATA
# --------------------------------------------------
# Filnavn
file_name = "data_20261201.parquet"

# Find projektmappen P3_DVML
try:
    project_root = Path(__file__).resolve().parent.parent    # Når scriptet køres som fil
except NameError:
    project_root = Path.cwd()                                # Når koden køres interaktivt

# Konstruer filstien
file_path = project_root / "data" / file_name

# Indlæs data
df = pd.read_parquet(file_path)

# Opret månedlig periode
df['periode'] = df['dato'].dt.to_period('M')     # Dato: 2026-06-30	bliver til Periode: 2026-06

# Opret ATC5-kolonne
df['atc5'] = df['atc_kode']

# Aggregér tilskud på ATC5-niveau
df = (
    df.groupby(['område', 'atc5', 'år', 'periode'])
    ['tilskud']
    .sum()
    .reset_index()
)

# Vis de første 10 observationer
print(df.head(10))

# Vis alle kolonnenavne
print(df.columns.tolist())

# Vis datasættets dimensioner
print(df.shape)

# Vis datatyper
print(df.dtypes)


# --------------------------------------------------
# 2. OPDEL DATA
# --------------------------------------------------

finalTestYear = 2025            # Året reserveres til den endelig test
incompleteYear = 2026           # Året er endnu ikke afsluttet

CV_DATA = df[df['år'] <  finalTestYear].copy()          # Opret CV data med alle observationer før 2025
TEST_DATA = df[df['år'] == finalTestYear].copy()        # Opret separat test data med observationer fra 2025
                                                        # År 2026 indgår ikke i CV_DATA eller TEST_DATA

valYears = [2022, 2023, 2024]   # År der bruges som valideringsår
cutoffs = [1, 4, 7]             # Sidste kendte måned ved hvert prognosetidspunkt
                                # Q1 = januar, Q2 = april, Q3 = juli
lag = [1,2]                   # Antal måneder tilbage fra afskæringsmåneden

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

gruppe = ['område', 'atc5', 'år']   # Alle observationer med samme region, ATC3-gruppe og år samles.

def tilskud_n_måneder_før(data, afskæringsmåned, n): # Lag features af tilskud
    k = data.copy() # Laver en copy af træningsdata
    k['_mål'] = k['periode'] + n # Ny kolonne '_mål', hvor n måneder lægges til datoen i 'periode'
    k = k[k['_mål'].dt.month == afskæringsmåned] # Behold rækker, hvor måneden i 'periode' er afskæringsmåneden
    k['år'] = k['_mål'].dt.year # Ny kolonne 'år' ud fra '_mål' kolonnen
    kolonne = (
        'tilskud_afskæringsmåned'
        if n == 0
        else f'tilskud_{n}_md_før'
    )
    return k[gruppe + ['tilskud']].rename(columns={'tilskud': kolonne})

def tilskud_gennemsnit_sidste_tre_måneder(data, afskæringsmåned):
    k = data.copy()
    # Find de tre måneder før afskæringsmåneden
    k = k[
        k['periode'].dt.month.isin([
            ((afskæringsmåned - 2 - 1) % 12) + 1,
            ((afskæringsmåned - 1 - 1) % 12) + 1,
            afskæringsmåned
        ])
    ].copy()
    # Beregn gennemsnit pr. område, ATC3 og år
    k = (
        k.groupby(gruppe)['tilskud']
        .mean()
        .reset_index(name='gns_3_md_før')
    )
    return k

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

        # X_train: kendte udgifter til og med afskæringsmåned
        X_train = (
            træningsdata[
                træningsdata['periode'].dt.month <= afskæringsmåned  # Behold kun de kendte måneder
            ]
            .groupby(gruppe)['tilskud']                              # Gruppér efter region, ATC3 og år / linje #48
            .sum()                                                   # Læg udgifterne sammen inden for hver grupper
            .reset_index(name='kendt_i_år')                          # Lav resultatet til en tabel og navngiv summen 'kendt_i_år'
        )

        X_train = X_train.merge(
            tilskud_gennemsnit_sidste_tre_måneder(kendt, afskæringsmåned),
            on=gruppe,
            how='left'
        )

        for n in lag:
            kol = (
                'tilskud_afskæringsmåned'
                if n == 0
                else f'tilskud_{n}_md_før'
            )

            X_train = X_train.merge(
                tilskud_n_måneder_før(kendt, afskæringsmåned, n),
                on=gruppe,
                how='left'
            )

            X_train[kol] = X_train[kol].fillna(0)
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
        train_samlet = X_train.merge(
            y_train, on=gruppe, how='inner'
        )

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
        val_kendt = kendt[
            (kendt['område'] == 'Region Nordjylland') &     # sikre, at valideringen kun er for Nordjylland
            (kendt['år'] == år)
        ]

        # X_val: udgifter kendt på prognosetidspunktet
        X_val = (
            val_kendt.groupby(gruppe)['tilskud']
            .sum()
            .reset_index(name='kendt_i_år')
        )

        X_val = X_val.merge(
            tilskud_gennemsnit_sidste_tre_måneder(kendt, afskæringsmåned),
            on=gruppe,
            how='left'
        )

        for n in lag:
            kol = (
                'tilskud_afskæringsmåned'
                if n == 0
                else f'tilskud_{n}_md_før'
            )

            X_val = X_val.merge(
                tilskud_n_måneder_før(kendt, afskæringsmåned, n),
                on=gruppe,
                how='left'
            )

            X_val[kol] = X_val[kol].fillna(0)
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
        val_samlet = X_val.merge(
            y_val, on=gruppe, how='outer').fillna(0)        # how='outer' beholder alle ATC3-grupper, der har registrerede udgifter på et tidspunkt i året, uanset om de forekommer før eller efter afskæringsmåneden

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
    n_estimators=800,                   # Antal boosting-runder (træer)
    learning_rate=0.23,                  # Bidrag pr. træ. Lavere (0.01-0.1) kræver flere træer, men generaliserer ofte bedre
    early_stopping_rounds=None,         # Stop når eval_set ikke forbedres i N runder. Kræver eval_set i fit()

    # Træernes struktur
    max_depth=7,                        # Maks. dybde. Højere = mere komplekse træer og større risiko for overfitting
    max_leaves=0,                       # Maks. antal blade. 0 = ingen grænse. Mest relevant med grow_policy='lossguide'
    min_child_weight=4,                 # Min. vægt i et blad (≈ antal rækker ved squarederror). Højere = mere forsigtig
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


for (år, afskæringsmåned) in X_train_alle:              # Alle 9 folds
    X_train = X_train_alle[(år, afskæringsmåned)]
    y_train = y_train_alle[(år, afskæringsmåned)]
    X_val = X_val_alle[(år, afskæringsmåned)]
    y_val = y_val_alle[(år, afskæringsmåned)]

    features = (['kendt_i_år'] + ['tilskud_afskæringsmåned' if n == 0
                else f'tilskud_{n}_md_før'
                for n in lag])
    model.fit(X_train[features], y_train['rest_året'])     # Trænes forfra i hvert fold
    pred = model.predict(X_val[features])

    # 5. EVALUERINGSMÅL
    # Fejlen måles på Nordjyllands årsresultat ikke på de enkelte ATC3-grupper

    # Facit hentes direkte fra data så det ikke afhænger af hvordan X_val og y_val er sat sammen
    nordjylland = CV_DATA[
        (CV_DATA['område'] == 'Region Nordjylland') &
        (CV_DATA['år'] == år)
    ]

    kendt_i_år = nordjylland[nordjylland['periode'].dt.month <= afskæringsmåned]['tilskud'].sum()  # Kendt forbrug til og med afskæringsmåned
    årsresultat = nordjylland['tilskud'].sum()          # Faktisk forbrug i hele året

    årsprognose = kendt_i_år + pred.sum()               # Kendt forbrug + modellens gæt på resten af året
    fejl = årsprognose - årsresultat                    # Positiv = for højt, negativ = for lavt
    fejl_pct = fejl / årsresultat * 100

    fejl_alle[(år, afskæringsmåned)] = {
        'årsprognose': årsprognose,
        'årsresultat': årsresultat,
        'fejl': fejl,
        'fejl_pct': fejl_pct,
    }


    print(år, afskæringsmåned,
          '| Fejl:', round(fejl / 1e6, 1), 'mio. kr.',
          '| Fejl:', round(fejl_pct, 2), '%')



# --------------------------------------------------
# 6. SAMLET PR. PROGNOSETIDSPUNKT (2022-2024)
# --------------------------------------------------

opsummering = {}                                    # Gemmer MAE, MAPE og ME for hvert prognosetidspunkt

for afskæringsmåned in cutoffs:

    # Start med nul
    sum_absolut_fejl = 0
    sum_absolut_fejl_pct = 0
    sum_fejl = 0

    for år in valYears:                             # 2022, 2023, 2024
        resultat = fejl_alle[(år, afskæringsmåned)]

        sum_absolut_fejl = sum_absolut_fejl + abs(resultat['fejl'])               # Til MAE: fejl uden fortegn
        sum_absolut_fejl_pct = sum_absolut_fejl_pct + abs(resultat['fejl_pct'])   # Til MAPE: procentfejl uden fortegn
        sum_fejl = sum_fejl + resultat['fejl']                                    # Til ME: fejl med fortegn

    # Del med antal år for at få gennemsnittet
    antal_år = len(valYears)

    MAE = sum_absolut_fejl / antal_år / 1e6         # Gennemsnitlig absolut prognosefejl, mio. kr.
    MAPE = sum_absolut_fejl_pct / antal_år          # Gennemsnitlig absolut procentfejl, %
    ME = sum_fejl / antal_år / 1e6                  # Gennemsnitlig prognosefejl med fortegn, mio. kr.

    opsummering[afskæringsmåned] = {'MAE': MAE, 'MAPE': MAPE, 'ME': ME}

    print(afskæringsmåned,
          '| MAE:', round(MAE, 1), 'mio. kr.',
          '| MAPE:', round(MAPE, 2), '%',
          '| ME:', round(ME, 1), 'mio. kr.')
