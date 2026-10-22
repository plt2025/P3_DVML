import pandas as pd

dfKR = pd.read_csv('data/kvartalsrapport.csv', encoding="cp1252", sep=";", usecols=["aar", "kvartal", "prognose_mio"])
dfaar = pd.read_csv('data/aarsResultater.csv', encoding="cp1252", sep=";", usecols=["aar", "regnskab_mio"])

df = dfKR.merge(dfaar, on="aar", how="left", validate="many_to_one")
df["fejl"] = df["prognose_mio"] - df["regnskab_mio"]

df['fejl'] = df['prognose_mio'] - df['regnskab_mio']
df['abs_fejl'] = df['fejl'].abs()
df['kvad_fejl'] = df['fejl'] ** 2
df['pct_fejl'] = df['abs_fejl'] / df['regnskab_mio'] * 100

evaldf = df.groupby('kvartal').agg(
    bias=('fejl', 'mean'),
    mae=('abs_fejl', 'mean'),
    rmse=('kvad_fejl', lambda x: x.mean() ** 0.5),
    mape=('pct_fejl', 'mean'),
).round(1)

print(df)
print(evaldf)