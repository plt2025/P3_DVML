import pandas as pd

def clean_region_df(path):
    raw = pd.read_excel(path, header=None)
    maaneder = (raw.iloc[2, 1:]      # række 2 (MånedÅr), uden første kolonne
                .astype(str)         # alt til tekst, så .str virker
                .str.strip()         # fjern mellemrum før og efter
                .tolist())           # Series -> liste
    df = raw.iloc[4:].reset_index(drop=True)   # drop de fire overskriftsrækker
    df.columns = ["ATC5"] + maaneder
    df["ATC5"] = df["ATC5"].str.split(" ").str[0]   # behold kun koden, fx "A01AA01"
    df[maaneder] = df[maaneder].apply(pd.to_numeric, errors="coerce")
    return df

regioner = ["regionhoved", "regionmidt", "regionnord", "regionsjael", "regionsyd"]
perioder = ["2021-2023", "2024-2025"]

df_regioner = {}

for r in regioner:
    a = clean_region_df(f"data/brugeredata/brugere_{perioder[0]}_{r}.xlsx")
    b = clean_region_df(f"data/brugeredata/brugere_{perioder[1]}_{r}.xlsx")
    df_regioner[r] = a.merge(b, on="ATC5", how="outer")

# Liste, der skal samle de enkelte regioners DataFrames
dele = []
# Gennemløb en dictionary, hvor nøglen er regionens navn (r)
# og værdien er den tilhørende DataFrame (df)
for r, df in df_regioner.items():
    df = df.copy()                  # Arbejd på en kopi, så originalen ikke ændres
    df.insert(1, "region", r)       # Ny kolonne "region" på plads 1 (lige efter ATC5)
    dele.append(df)                 # Tilføj den udvidede DataFrame til listen

# Sæt alle regionernes DataFrames sammen til en samlet df
# ignore_index=True giver et nyt, sammenhængende indeks (0, 1, 2, ...)
df = pd.concat(dele, ignore_index=True)

# Find alle kolonner, der indeholder månedsdata
maaned_cols = df.columns.drop(["ATC5", "region"])

# Omform data fra bredt til langt format ("melt"):
# Hver månedskolonne bliver til rækker med en periode og en værdi
brugere_df = pd.melt(
    df,
    id_vars=["ATC5", "region"],
    value_vars=maaned_cols,
    var_name="periode",
    value_name="brugere"
)

# Konverter periode til månedlig Period
måneder = {
    'Jan': '01', 'Feb': '02', 'Mar': '03',
    'Apr': '04', 'Maj': '05', 'Jun': '06',
    'Jul': '07', 'Aug': '08', 'Sep': '09',
    'Okt': '10', 'Nov': '11', 'Dec': '12'
}

# Konverter periode-teksten (fx "Jan 2023") til en månedlig Period (fx 2023-01)
brugere_df["periode"] = pd.PeriodIndex(
    brugere_df["periode"].apply(
        # x.split()[0] = måned (fx "Jan"), x.split()[1] = år (fx "2023")
        lambda x: f"{x.split()[1]}-{måneder[x.split()[0]]}"),
    freq="M"                        # Frekvens: månedlig
)

# Omdøb kolonnenavne
brugere_df = brugere_df.rename(columns={"ATC5": "atc5", "region": "område"})

# Sortér efter område, ATC5 og periode
brugere_df = brugere_df.sort_values(
    by=["område", "atc5", "periode"]).reset_index(drop=True)

# omdøb region navne
region_navne = {
    "regionhoved": "Region Hovedstaden",
    "regionmidt":  "Region Midtjylland",
    "regionnord":  "Region Nordjylland",
    "regionsjael": "Region Sjælland",
    "regionsyd":   "Region Syddanmark",
}
brugere_df["område"] = brugere_df["område"].map(region_navne)

# drop alle rækker der er tomme i atc5 kolonnen
brugere_df = brugere_df.dropna(subset=['atc5'])

# gem som parquet fil
brugere_df.to_parquet(f'data/df_brugere.parquet', compression='zstd', compression_level=10)
