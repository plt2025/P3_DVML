# Tabel 3B fra medicintilskud
# Data cleaning
import pandas as pd
from pathlib import Path

# Henter filen fra Downloads
fil = Path.home() / "Downloads" / "medicintilskud_raw.parquet"

# Laver en dataframe ud fra filen uden de første 6 rækker, da de er tomme
df = pd.read_parquet(fil)

# Fjerner rækker med tommefelter (omkring 2000 rækker fjernet)
df = df.dropna()

# Lave alle kategorisk data til små bogstaver
df = df.map(lambda x: x.lower() if isinstance(x, str) else x)

# Vis alle kolonner
pd.set_option("display.max_columns", None) # Ingen grænse for antallet af kolonner Pandas må vise
pd.set_option("display.width", None) # Ingen grænse for den samlede skærmbredde

# Alle kolonne navne med små bogstaver
df.columns = df.columns.str.lower()

# tjek datatyper
print(df.dtypes)

# tjek ens rækker. 2 ens rækker vil tælle 1
print (f"Antal ens rækker i alt: {df.duplicated().sum()}")

# tjek for negative værdier eller usandsynlige værdier
tal_kolonner = [
    'omsætning, kr.',
    'egenbetaling, kr.',
    'mængdesalg',
    'pris, kr. pr. solgt enhed'
]

# Tæl hvor mange negative værdier der er i hver kolonne
negative_counts = (df[tal_kolonner] < 0).sum()
print("Antal negative værdier:")
print(negative_counts)

# tjekker tommefelter i hver kolonne
print("Antal tomme felter i hver kolonne:")
print(df.isna().sum())

# printer de første fem datarækker
print(df.head())

# Find alle numeriske kolonner
numeriske_kolonner = df.select_dtypes(include='number').columns

# fjerner en outlier, hvor prisen af en solgt enhed var -8.053312e+15 kr.
df = df.drop(407153)

# Vis top 3 højeste og laveste værdier for hver numerisk kolonne
for kolonne in numeriske_kolonner:
    print(f"\n{'=' * 50}")
    print(f"Kolonne: {kolonne}")

    print("\nTop 3 højeste værdier:")
    print(df.nlargest(3, kolonne)[[kolonne]])

    print("\nTop 3 laveste værdier:")
    print(df.nsmallest(3, kolonne)[[kolonne]])


# Save cleaned dataframe
cleaned_fil = Path.home() / "Downloads" / "medicintilskud_cleaned.parquet"

df.to_parquet(cleaned_fil, index=False)

print(f"Cleaned data saved to: {cleaned_fil}")
