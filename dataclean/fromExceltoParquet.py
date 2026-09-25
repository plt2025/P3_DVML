import pandas as pd

df = pd.read_excel("data/medicintilskud-juni-2026-udgivet-08092026.xlsx", sheet_name="Tabel 3B - Produktnavn, Region", header=6, usecols="B:R")

print(df.head())

df.to_parquet("data/data_2026_09_25.parquet")
