import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix

# Placering af Excel-filen
fil = Path.home() / "Downloads" / "medicintilskud-juni-2026-udgivet-08092026.xlsx"

# Læs Tabel 3A
df = pd.read_excel(
    fil,
    sheet_name="Tabel 4A - Distributor, Danmark",
    header=6
)

# Fjern den tomme første kolonne
df = df.iloc[:, 1:]

# Fjern eventuelle helt tomme rækker
df = df.dropna(how="all")

# Vis alle kolonner
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)

print("\nKolonner:")
for kolonne in df.columns:
    print("-", kolonne)

print("\nDe første 10 rækker:")
print(df.head(10).to_string(index=False))

print("\nAntal rækker:", len(df))

udgift = "Regionale udgifter til medicintilskud, kr."
virksomhed = "Distribuerende virksomhed"

# Sørg for, at udgifterne er tal
df[udgift] = pd.to_numeric(df[udgift], errors="coerce")

# Opret en dato ud fra år og måned
df["Dato"] = pd.to_datetime(
    dict(year=df["År"], month=df["Måned"], day=1),
    errors="coerce"
)

# 1. Samlede tilskudsudgifter pr. måned
månedlige = (
    df.groupby("Dato")[udgift]
    .sum()
    .sort_index()
    / 1_000_000
)

plt.figure(figsize=(12, 5))
plt.plot(månedlige.index, månedlige.values)
plt.title("Tilskudsudgifter pr. måned – hele Danmark")
plt.xlabel("Måned")
plt.ylabel("Udgifter (mio. kr.)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 2. De 10 største distributører i 2025
top10 = (
    df.loc[df["År"] == 2025]
    .groupby(virksomhed)[udgift]
    .sum()
    .nlargest(10)
    .sort_values()
    / 1_000_000
)

plt.figure(figsize=(10, 6))
top10.plot.barh()
plt.title("10 distributører med størst tilskudsudgift i 2025")
plt.xlabel("Udgifter (mio. kr.)")
plt.ylabel("")
plt.tight_layout()
plt.show()

df["Dato"] = pd.to_datetime(
    dict(year=df["År"], month=df["Måned"], day=1)
)

måned = df.groupby("Dato").agg(
    tilskud=("Regionale udgifter til medicintilskud, kr.", "sum"),
    omsætning=("Omsætning, kr.", "sum"),
    egenbetaling=("Egenbetaling, kr.", "sum"),
    antal_produkter=("Produktnavn", "nunique")
)

# Vis beløb i mio. kr.
for kolonne in ["tilskud", "omsætning", "egenbetaling"]:
    måned[kolonne] /= 1_000_000

df["Mængde_DDD"] = pd.to_numeric(
    df["Mængdesalg"], errors="coerce"
).where(df["Mængdesalgsenhed"] == "DDD")

måned["mængdesalg_mio_DDD"] = (
    df.groupby("Dato")["Mængde_DDD"].sum(min_count=1)
    / 1_000_000
)

scatter_matrix(
    måned,
    figsize=(11, 11),
    diagonal="hist",
    alpha=0.7
)

plt.suptitle("Sammenhænge mellem månedlige variable", y=1.02)
plt.tight_layout()
plt.show()

