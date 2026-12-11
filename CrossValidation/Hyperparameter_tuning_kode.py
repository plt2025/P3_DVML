# Denne fil kan ikke køres, den skal indsættes i predict_growth_rate_val_alle.py
model_base = model # Copy af model

# Hyperparameter tuning på disse parametre
param_grid = {
    'gamma': [0, 0.1, 0.5, 1], # Høj værdi straffer antallet af blade
    'reg_lambda': [0, 0.1, 0.5, 1], #  Høj værdi straffer blad-vægtene ud fra deres kvadrerede størrelse (hjælper med at reducere overfitting)
    'learning_rate': [0.01, 0.05, 0.1, 0.2], # Læringsraten > 0
    'n_estimators': [1000, 2000, 3000, 4000], # Antal træer
    'max_depth': [3, 4, 5, 6] # Maks trædybde
}

def lav_træning(X_train, y_train):
    if BRUG_MIN_BELØB: # True
        mindste_beløb = MIN_BELØB  # Mindste beløb er 1000 kr.
    else:
        mindste_beløb = 0 # Mindste beløb er 0 kr.
    med = X_train['rest_sidste_år'] > mindste_beløb # Træner kun på tidsrækker, som har et rest_sidste_år større end mindste_beløb
    vægt = None
    if BRUG_VÆGT: # True
        b = X_train.loc[med, 'rest_sidste_år'] # Rækker i 'rest_sidste_år', som er større end mindste beløb er i X_train.
        vægt = b / b.mean() # Vægten er 'rest_sidste_år' / gns af 'rest_sidste_år'
    y = y_train['vækst'] if TARGET == 'vækst' else y_train['rest_året'] # Vælger vækst som target
    return med, y, vægt # return rækker som er med i X_train, y_train og vægt

bedste_params = {}      # {afskæringsmåned: bedste parametre}

for c in cutoffs:
    scores = [] # liste for scoren for hver parameterkombination
    for params in ParameterGrid(param_grid): # For hver kombination af parametre fra param_grid
        fejl_pr_år = [] # liste for fejlene for én parameterkombination
        for years in validationYear:
            # Definere træningsdata og valideringsdata for et fold
            X_tr, y_tr = X_train_alle[(years, c)], y_train_alle[(years, c)]
            X_va = X_val_alle[(years, c)]

            # function returnerer med, y, vægt
            med, y, vægt = lav_træning(X_tr, y_tr)
            m = clone(model_base).set_params(**params) # clone(model_base) er copy af model_base. set_params sætter hyperparametre på kopien.
            m.fit(X_tr.loc[med, FEATURES], y.loc[med], sample_weight=vægt) # træner modellen

            if TARGET == 'vækst':
                p_rest = m.predict(X_va[FEATURES]) * X_va['rest_sidste_år']
            else:
                p_rest = m.predict(X_va[FEATURES])

            # Fejl på årsniveau pr. region (samme mål som i resultater)
            for region in REGIONER:
                i_reg = (X_va['område'] == region).values # Boolsk maske, der udvælger valideringsrækkerne for den aktuelle region
                region_i_år = cv_tilskud[(cv_tilskud['område'] == region) & (cv_tilskud['år'] == years)] # Faktiske tilskud for regionen i det valgte år
                kendt_total = region_i_år.loc[region_i_år['periode'].dt.month <= c, 'tilskud'].sum() # Summen af de kendte måneder
                faktisk = region_i_år['tilskud'].sum() # Faktiske samlede tilskud for hele året
                prog = kendt_total + np.asarray(p_rest)[i_reg].sum() # kendte + modellens forudsigelse af resten af året
                fejl_pr_år.append((faktisk - prog) ** 2) # Gem kvadreret fejl (prognose minus facit) for denne region og dette år
        scores.append((np.sqrt(np.mean(fejl_pr_år)), params)) # for hvert år der valideres, tilføj gennemsnitet af fejl pr. år og hyperparametre

    bedste_rmse, bedste = min(scores, key=lambda s: s[0])
    bedste_params[c] = bedste
    print(f"Cutoff {c}: bedste parametre {bedste} (RMSE {bedste_rmse/1e6:.2f} mio. kr.)")