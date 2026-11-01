# =========== Første forsøg på XG Boost ========

import pandas as pd
import numpy as np
import holidays
import xgboost as xgb
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

df = pd.read_parquet(f'data/data_20261007.parquet', 
                     columns=['dato', 'år', 'kvartal', 'måned', 'område', 'atc_kode', 'tilskud'])

antal_nan = df['tilskud'].isna().sum()
print(antal_nan)
nan_raekker = df[df['tilskud'].isna()]


# =========== Panel =============
panel = df[['område', 'atc_kode', 'dato', 'tilskud']].copy()
panel['atc3'] = panel['atc_kode'].str[:4]
panel = panel.groupby(['område', 'dato', 'atc3'], as_index=False)['tilskud'].sum()
refYear = 2020
refMonth = 1
panel['time'] = (panel['dato'].dt.year - refYear) * 12 + (panel['dato'].dt.month - refMonth)

s = panel.groupby(['område', 'atc3'])['time'].agg(['min', 'count'])
s['forventet'] = panel['time'].max() - s['min'] + 1   # fra seriens første måned til seneste måned i data
s['huller'] = s['forventet'] - s['count']
print(s['huller'].sum(), 'manglende måneder fordelt på', (s['huller'] > 0).sum(), 'serier')

# =========== KALENDER =============
kalender = df[['dato']].copy().drop_duplicates().sort_values('dato')
kalender['time'] = (kalender['dato'].dt.year - refYear) * 12 + (kalender['dato'].dt.month - refMonth) 

start = kalender['dato'].values.astype('datetime64[M]')
slut = kalender['dato'].values.astype('datetime64[D]') + 1
dk_helligdage = holidays.DK(years=range(2020, 2026))                 # AI
helligdage_liste = np.array(list(dk_helligdage.keys()), dtype='datetime64[D]')   # AI

kalender['hverdage'] = np.busday_count(start, slut, holidays=helligdage_liste)   #AI


# =========== FOLDS ==============
folds = df[['år', 'kvartal', 'dato']].copy()

folds['fold_id'] = folds['dato'].dt.to_period("Q")



df = df.set_index('dato').sort_index(ascending=True)

dfplot = df[['tilskud']]

dfplot

dfplot.plot(style='.', figsize=(15, 5))
plt.show()


train = df.loc[df['year'] < 2025]
test = df.loc[df['year'] == 2025]

FEATURES = ['år', 'måned']
TARGET = 'tilskud'

X_train = train[FEATURES]
y_train = train[TARGET]
X_test = test[FEATURES]
y_test = test[TARGET]

model = xgb.XGBRegressor(n_estimators = 1000, early_stopping_rounds = 50)
model.fit(X_train, y_train,
        eval_set = [(X_train, y_train), (X_test, y_test)],
        verbose = True)


preds = model.predict(X_test)

res = test[['dato', 'tilskud']].copy()
res['pred'] = preds