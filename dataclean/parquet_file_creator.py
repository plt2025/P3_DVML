import pandas as pd
from pathlib import Path

# 1. Stier til dine filer
excel_fil = Path.home() / "Downloads" / "medicintilskud.xlsx"
parquet_fil = Path.home() / "Downloads" / "medicintilskud_raw.parquet"

print("Indlæser Excel-fil (dette tager lidt tid første gang)...")

# 2. Læs Excel-filen og fjern tomme rækker/kolonner
df = Path
df = pd.read_excel(excel_fil, header=6)
df = df.iloc[:, 1:]
df.columns = df.columns.str.lower()

# 3. Gem som Parquet
df.to_parquet(parquet_fil, index=False)

print(f"Succes! Filen er oprettet og gemt som: {parquet_fil}")
