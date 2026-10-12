# =========== Første forsøg på Naive / No-Change_model ========

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import Naive

df = pd.read_parquet(f'data/data_20261007.parquet')

kode = df['atc_kode'].str.rstrip('*')
df['atc4'] = kode.str[:5]
df['atc3'] = kode.str[:4]

# Opsætningen af tidsserie i dataframe
data = (
    df[df["år"].between(2020, 2025)]                    # 1. kun hele kalenderår
    .groupby(["atc3", "område", "år"])["tilskud"].sum() # 2. summer måneder og produkter
    .unstack("år", fill_value=0)                        # 3. manglende år = 0 ...
    .stack()
    .reset_index(name="y")
)

# statsforecast bruger 'ds' og 'y'. Ved brug af time_col og target_col kan bruges selvvalgt navne.
data = (
    data.assign(unique_id=data["atc3"] + "|" + data["område"])
    .rename(columns={"år": "ds"})
    [["unique_id", "ds", "y"]]
)

# Unik key, så må ikke være duplikat. Angiveligt kommer der ingen warning.
print(data.duplicated(["unique_id", "ds"]).sum())   # skal give 0

#angivelse af modellen
sf = StatsForecast(models=[Naive()], freq=1)
#køring af modellen
cv = sf.cross_validation(df=data, h=1, step_size=1, n_windows=5, time_col="ds", target_col="y")

# 1. Samlet vækstfejl pr. år (Linnér a)
tot = cv.groupby("ds")[["y", "Naive"]].sum()
tot["vækstfejl_pp"] = (tot["Naive"] - tot["y"]) / tot["Naive"] * 100
tot.round(1)

# 2. Fejl pr. ATC3-gruppe på tværs af regioner (Linnér b)
cv[["atc3", "område"]] = cv["unique_id"].str.split("|", expand=True)
g = cv.groupby(["atc3", "ds"])[["y", "Naive"]].sum()
g["fejl_mio"] = (g["Naive"] - g["y"]) / 1e6
print(g.sort_values("fejl_mio", key=abs, ascending=False).head(10).round(1))