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


# Dictironaries til lagring af data
y_val_alle = {}                 # Faktiske målvariable til validering

X_train_alle = {}               # Træningsdata for hvert fold
X_val_alle = {}                 # Valideringsfeatures for hvert fold



for år in valYears:
    for cutoff in cutoffs:
        grænse = pd.Period(year= år, month= cutoff, freq='M')
        kendt = CV_DATA[CV_DATA['periode'] <= grænse]
        skjult = df[(df['periode'] > grænse) & (df['periode'].dt.year == år)]

        #2020 kommer ikke med & valideringsåret kommer ikke med måned & kun jan–cutoff i hvert træningsår
        X_train = kendt[(kendt['år'] >= 2021) & (kendt['år'] < år) & (kendt['periode'].dt.month <= cutoff)]
        X_train = (X_train.groupby(['område', 'atc3', 'år'])['tilskud'].sum())
        X_train = X_train.rename('kendt_i_år').reset_index()
        
        #2020 kommer ikke med & valideringsåret kommer ikke med måned & cutoff måned kommer ikke med
        y_train = kendt[(kendt['år'] >= 2021) & (kendt['år'] < år) & (kendt['periode'].dt.month > cutoff)]
        y_train = y_train.groupby(['område', 'atc3', 'år'])['tilskud'].sum().rename('rest_året').reset_index()

        #merge x_train og y_train
        X_train = X_train.merge(y_train, on= ['område', 'atc3', 'år'], how='outer').fillna(0)
        X_train['cutoff'] = cutoff
        X_train['val_år'] = år

        X_train_alle[(år, cutoff)] = X_train

        # validering kun på Nordjylland
        y_val = skjult[skjult['område']=='Region Nordjylland']
        y_val = y_val.groupby('atc3')['tilskud'].sum()
        y_val_alle[(år, cutoff)] = y_val

        # X_val
        X_val = kendt[kendt['område']=='Region Nordjylland']
        X_val = kendt[(kendt['år'] == år) & (kendt['periode'].dt.month <= cutoff)]
        X_val = (X_val.groupby(['område', 'atc3', 'år'])['tilskud'].sum())
        X_val = X_val.rename('kendt_i_år').reset_index()
        X_val_alle[(år, cutoff)] = X_val

        

        print(år, cutoff, 
              '| KENDT:', kendt['periode'].min(), 'til', kendt['periode'].max(),
              '| SKJULT:', skjult['periode'].min(), 'til', skjult['periode'].max())
