import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. HENT DATA
# --------------------------------------------------
# Filnavn
file_name = "data_atc3_20261116.parquet"

# Find projektmappen P3_DVML
project_root = Path(__file__).resolve().parent.parent

# Konstruer filstien
file_path = project_root / "data" / file_name

# Indlæs data
df = pd.read_parquet(file_path)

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


# --------------------------------------------------
# 3. GENNEMFØR TIDSBASERET CROSS-VALIDATION
# --------------------------------------------------

# Create Dictironaries til at gemme alle 9 datasplit

X_train_alle = {}                   # Features til træning
y_train_alle = {}                   # Målvariable til træning
X_val_alle = {}                     # Features yil validering
y_val_alle = {}                     # Faktiske målvariable til validering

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

        # X_train: kendte udgifter til og med afskæringsmåned
        X_train = (
            træningsdata[
                træningsdata['periode'].dt.month <= afskæringsmåned  # Behold kun de kendte måneder
            ]
            .groupby(gruppe)['tilskud']                              # Gruppér efter region, ATC3 og år / linje #48
            .sum()                                                   # Læg udgifterne sammen inden for hver grupper
            .reset_index(name='kendt_i_år')                          # Lav resultatet til en tabel og navngiv summen 'kendt_i_år'
        )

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
            y_val, on=gruppe, how='outer')        # how='outer' beholder alle ATC3-grupper, der har registrerede udgifter på et tidspunkt i året, uanset om de forekommer før eller efter afskæringsmåneden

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