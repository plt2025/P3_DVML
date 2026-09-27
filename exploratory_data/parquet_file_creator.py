import pandas as pd
from pathlib import Path

# Stier til dine filer
excel_fil = Path.home() / "Downloads" / "medicintilskud.xlsx"
parquet_fil = Path.home() / "Downloads" / "medicintilskud_raw.parquet"

print("Indlæser Excel-fil...")

# Læs Excel-filen
df = pd.read_excel(
    excel_fil,
    header=6
)

# Fjern den første kolonne
df = df.iloc[:, 1:]

# Gør kolonnenavne til små bogstaver
df.columns = df.columns.str.lower()

# Kontroller antal kolonner
print("Antal kolonner:", len(df.columns))
print("Kolonner:")
print(df.columns.tolist())

# Gem som Parquet
df.to_parquet(parquet_fil, index=False)

print(f"Succes! Filen er oprettet og gemt som: {parquet_fil}")