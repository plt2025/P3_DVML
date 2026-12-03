import pandas as pd
from pathlib import Path

# Filnavn
file_name = "data_20261201.parquet"

# Find projektmappen P3_DVML
try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:
    project_root = Path.cwd()

# Konstruer filstien
file_path = project_root / "data" / file_name

# Indlæs data
df = pd.read_parquet(file_path)

# Vis alle kolonner i konsollen
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# Vis de første 10 observationer
print("\nDe første 10 observationer:")
print(df.head(10))

# Vis alle kolonnenavne
print("\nKolonnenavne:")
print(df.columns.tolist())

# Vis datasættets dimensioner
print("\nDatasættets dimensioner:")
print(df.shape)

# Vis datatyper
print("\nDatatyper:")
print(df.dtypes)

# Find kolonner med ATC-koder
atc_kolonner = [
    kol for kol in df.columns
    if 'atc' in kol.lower()
]

print("\nATC-kolonner:")
print(atc_kolonner)

print("\nUdsnit af ATC-koder:")
print(df[atc_kolonner].head(20))

# Undersøg længden af ATC-koderne
print("\nLængde af ATC-koder:")
print(df['atc_kode'].str.len().value_counts(dropna=False))

# Opret ATC3 og ATC5
df['atc3'] = df['atc_kode'].str[:4]
df['atc5'] = df['atc_kode']

# Sammenlign antal unikke koder
print("\nAntal unikke ATC3-koder:")
print(df['atc3'].nunique())

print("\nAntal unikke ATC5-koder:")
print(df['atc5'].nunique())

# Vis et udsnit
print("\nSammenligning af ATC3 og ATC5:")
print(df[['atc3', 'atc5', 'atc_tekst',
          'produktnavn', 'tilskud']].head(20))