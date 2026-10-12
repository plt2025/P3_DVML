# =========== Første forsøg på Naive / No-Change_model ========

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive

df = pd.read_parquet(f'data/data_20261007.parquet')

kode = df['atc_kode'].str.rstrip('*')
df['atc4'] = kode.str[:5]
df['atc3'] = kode.str[:4]

# Opsætningen af tidsserie i dataframe
data = (
    df[df["år"].between(2020, 2025)]                    # 1. kun hele kalenderår
    .groupby(["atc3", "område", "dato"])["tilskud"].sum() # 2. summer måneder og produkter
    .unstack("dato", fill_value=0)                        # 3. manglende måneder = 0 ...
    .stack()
    .reset_index(name="y")
)

# statsforecast bruger 'ds' og 'y'. Ved brug af time_col og target_col kan bruges selvvalgt navne.
data = (
    data.assign(unique_id=data["atc3"] + "|" + data["område"])
    .rename(columns={"dato": "ds"})
    [["unique_id", "ds", "y"]]
)

# Unik key, så må ikke være duplikat. Angiveligt kommer der ingen warning.
print(data.duplicated(["unique_id", "ds"]).sum())   # skal give 0

#angivelse af modellen
sf = StatsForecast(models=[SeasonalNaive(12)], freq="ME")
#køring af model for kendt januar, og model for kendt januar til og med april.
cvJan = sf.cross_validation(df=data, h=11, step_size=12, n_windows=5, time_col="ds", target_col="y")
cvApr = sf.cross_validation(df=data, h=8, step_size=12, n_windows=5, time_col="ds", target_col="y")

# ds (dato) til genskabelse af feature.
cvJan["år"] = cvJan["ds"].dt.year
cvApr["år"] = cvApr["ds"].dt.year


jan = (data[data["ds"].dt.month == 1]
       .assign(år=lambda x: x["ds"].dt.year)
       .set_index(["unique_id", "år"])["y"]
       .rename("jan"))

feb = (data[data["ds"].dt.month == 2]
       .assign(år=lambda x: x["ds"].dt.year)
       .set_index(["unique_id", "år"])["y"]
       .rename("feb"))

mar = (data[data["ds"].dt.month == 3]
       .assign(år=lambda x: x["ds"].dt.year)
       .set_index(["unique_id", "år"])["y"]
       .rename("mar"))

apr = (data[data["ds"].dt.month == 4]
       .assign(år=lambda x: x["ds"].dt.year)
       .set_index(["unique_id", "år"])["y"]
       .rename("apr"))

rest11 = cvJan.groupby(["unique_id", "år"])[["y", "SeasonalNaive"]].sum()
rest08 = cvApr.groupby(["unique_id", "år"])[["y", "SeasonalNaive"]].sum()

aar11 = rest11.join(jan)
aar11["faktisk"] = aar11["jan"] + aar11["y"]
aar11["SæsonNaivJan"] = aar11["jan"] + aar11["SeasonalNaive"]
aar11 = aar11[["faktisk", "SæsonNaivJan"]].reset_index()
print(aar11.head())

aar08 = rest08.join([jan, feb, mar, apr])
aar08["kendt"] = aar08[["jan", "feb", "mar", "apr"]].sum(axis=1)
aar08["faktisk"] = aar08["kendt"] + aar08["y"]
aar08["SæsonNaivApr"] = aar08["kendt"] + aar08["SeasonalNaive"]
aar08 = aar08[["faktisk", "SæsonNaivApr"]].reset_index()
print(aar08.head())



# 1. Samlet vækstfejl pr. år
aarstotal = data.groupby(data["ds"].dt.year)["y"].sum()

totJan = aar11.groupby("år")[["faktisk", "SæsonNaivJan"]].sum()
totJan["forrige"] = aarstotal.shift(1).reindex(totJan.index)
totJan["vækstfejl_pp"] = (totJan["SæsonNaivJan"] - totJan["faktisk"]) / totJan["forrige"] * 100
print(totJan.round(2))

totApr = aar08.groupby("år")[["faktisk", "SæsonNaivApr"]].sum()
totApr["forrige"] = aarstotal.shift(1).reindex(totApr.index)
totApr["vækstfejl_pp"] = (totApr["SæsonNaivApr"] - totApr["faktisk"]) / totApr["forrige"] * 100
print(totApr.round(2))





aarstotal = data.groupby(data["ds"].dt.year)["y"].sum()

tot2 = aar.groupby("år")[["faktisk", "SæsonNaivJan"]].sum()
tot2["forrige"] = aarstotal.shift(1).reindex(tot2.index)
tot2["vækstfejl_pp"] = (tot2["SæsonNaivJan"] - tot2["faktisk"]) / tot2["forrige"] * 100
print(tot2["vækstfejl_pp"].round(2))



# 1. Samlet vækstfejl pr. ds
tot = cvJan.groupby("ds")[["y", "SeasonalNaive"]].sum()
tot["vækstfejl_pp"] = (tot["SeasonalNaive"] - tot["y"]) / tot["SeasonalNaive"] * 100
tot.round(2)

# 1. Samlet vækstfejl pr. år (Linnér a)
tot = cvJan.groupby("år")[["y", "SeasonalNaive"]].sum()
tot["vækstfejl_pp"] = (tot["SeasonalNaive"] - tot["y"]) / tot["SeasonalNaive"] * 100
tot.round(2)

# 2. Fejl pr. ATC3-gruppe på tværs af regioner (Linnér b)
cvJan[["atc3", "område"]] = cv["unique_id"].str.split("|", expand=True)
g = cvJan.groupby(["atc3", "ds"])[["y", "SeasonalNaive"]].sum()
g["fejl_mio"] = (g["SeasonalNaive"] - g["y"]) / 1e6
print(g.sort_values("fejl_mio", key=abs, ascending=False).head(10).round(1))