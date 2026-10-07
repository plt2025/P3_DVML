import pandas as pd
from datetime import date

# Læs Excel-filen
df = pd.read_excel("data/medicintilskud-juni-2026-udgivet-08092026.xlsx", sheet_name="Tabel 3B - Produktnavn, Region", header=6, usecols="B:R")

# Size tjek
df.info()
pd.set_option("display.max_columns", 20)

# Gem som Parquet
dato = date.today().strftime('%Y%m%d')     # 'yyyymmdd'
df.to_parquet(f'data/data_{dato}.parquet', compression='zstd', compression_level=10)