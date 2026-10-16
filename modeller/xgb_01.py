# =========== Første forsøg på XG Boost ========

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

df = pd.read_parquet(f'data/data_20261007.parquet', columns=['dato','år', 'måned', 'tilskud'])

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