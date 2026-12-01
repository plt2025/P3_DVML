import pandas as pd

# ==================================================
# FÆLLES: PRIS OG MÆNGDE PR. SERIE OG FOLD
# Bruges af analyse_trin3_prisindeks.py og analyse_trin4_maengdevaekst.py. Køres ikke selv.
#
# Beregner ud fra produktdata for hver serie (område, atc3) og hvert fold (år, afskæringsmåned):
#   - Det, der først kendes, når året er gået (kun til fejlanalyse, aldrig features):
#       orakel_pris_rest            prisen i resten af året mod samme måneder forrige år
#       orakel_pris_efter_afskæring prisen i resten af året mod prisen i afskæringsmåneden
#       orakel_mængde_rest          mængden i resten af året mod samme måneder forrige år
#   - Det, der kendes ved afskæringen:
#       mængdevækst_i_år, mængdevækst_3m, mængdevækst_3m_national
#       og andre kandidat-features, som blev undersøgt før trin 4
#
# Alle mål er forhold, hvor 1 betyder uændret.
# Pris og mængde regnes pr. mængdesalgsenhed og lægges først sammen i kroner,
# fordi mængder i forskellige enheder (pakninger, DDD, gram) ikke kan lægges sammen.
# ==================================================

SERIE = ['område', 'atc3']
ENHED = SERIE + ['mængdesalgsenhed']                 # Pris og mængde regnes inden for samme enhed
ENHED_NATIONAL = ['atc3', 'mængdesalgsenhed']        # Samme, men for hele landet


def sum_i_perioder(df, nøgle, perioder, kolonner):
    """Summen af kolonner i de valgte måneder pr. nøgle."""
    return df[df['periode'].isin(perioder)].groupby(nøgle)[kolonner].sum()


def prisindeks(df, nøgle, gruppe, basis, pris_perioder):
    """Mængderne i basis opgjort til prisen i pris_perioder, divideret med tilskuddet i basis."""
    kurv = sum_i_perioder(df, nøgle, basis, ['tilskud', 'mængdesalg'])
    kurv = kurv[(kurv['tilskud'] > 0) & (kurv['mængdesalg'] > 0)]
    nu = sum_i_perioder(df, nøgle, pris_perioder, ['tilskud', 'mængdesalg'])
    pris_nu = (nu['tilskud'] / nu['mængdesalg'].where(nu['mængdesalg'] > 0)).reindex(kurv.index)
    kurv = kurv.assign(til_ny_pris=kurv['mængdesalg'] * pris_nu).dropna(subset=['til_ny_pris'])
    pr_gruppe = kurv.groupby(level=gruppe)[['til_ny_pris', 'tilskud']].sum()
    return pr_gruppe['til_ny_pris'] / pr_gruppe['tilskud']


def mængdeindeks(df, nøgle, gruppe, basis, nu_perioder):
    """Mængderne i nu_perioder opgjort til prisen i basis, divideret med tilskuddet i basis."""
    kurv = sum_i_perioder(df, nøgle, basis, ['tilskud', 'mængdesalg'])
    kurv = kurv[(kurv['tilskud'] > 0) & (kurv['mængdesalg'] > 0)]
    mængde_nu = sum_i_perioder(df, nøgle, nu_perioder, 'mængdesalg').reindex(kurv.index).fillna(0)
    kurv = kurv.assign(til_gammel_pris=mængde_nu * kurv['tilskud'] / kurv['mængdesalg'])
    pr_gruppe = kurv.groupby(level=gruppe)[['til_gammel_pris', 'tilskud']].sum()
    return pr_gruppe['til_gammel_pris'] / pr_gruppe['tilskud']


def pris_og_mængde_pr_serie(produktfil, valideringsår=(2022, 2023, 2024), måneder=(1, 4, 7)):
    """Én række pr. serie og fold med de mål, der er beskrevet øverst."""
    d = pd.read_parquet(produktfil)
    d = d[d['år'] <= max(valideringsår)].copy()
    d['atc3'] = d['atc_kode'].str[:4]
    d['periode'] = d['dato'].dt.to_period('M')

    # Tilskud og mængde pr. enhed og måned (regionalt og nationalt), tilskud pr. serie og antal produkter
    mængde = d.dropna(subset=['mængdesalg']).groupby(ENHED + ['periode'], as_index=False)[['tilskud', 'mængdesalg']].sum()
    mængde_national = mængde.groupby(ENHED_NATIONAL + ['periode'], as_index=False)[['tilskud', 'mængdesalg']].sum()
    tilskud = d.groupby(SERIE + ['periode'], as_index=False)[['tilskud', 'omsætning']].sum()
    produkter = d[d['tilskud'] > 0].groupby(SERIE + ['atc_kode', 'produktnavn', 'periode'], as_index=False)['tilskud'].sum()
    alle_serier = pd.MultiIndex.from_frame(tilskud[SERIE].drop_duplicates())

    dele = []
    for år in valideringsår:
        for måned in måneder:
            afskæring = pd.Period(year=år, month=måned, freq='M')
            kendt = pd.period_range(f'{år}-01', afskæring, freq='M')            # januar til afskæringen
            rest = pd.period_range(afskæring + 1, f'{år}-12', freq='M')        # resten af året
            tre = pd.period_range(end=afskæring, periods=3, freq='M')          # de seneste tre måneder
            hele_forrige = pd.period_range(f'{år - 1}-01', f'{år - 1}-12', freq='M')
            # "- 12" giver de samme måneder året før
            f = pd.DataFrame(index=alle_serier)

            # --- Først kendt, når året er gået (kun til fejlanalyse) ---
            pris_ved_afskæring = prisindeks(mængde, ENHED, SERIE, rest - 12, [afskæring])
            f['orakel_pris_rest'] = prisindeks(mængde, ENHED, SERIE, rest - 12, rest)
            f['orakel_pris_efter_afskæring'] = f['orakel_pris_rest'] / pris_ved_afskæring
            f['orakel_mængde_rest'] = mængdeindeks(mængde, ENHED, SERIE, rest - 12, rest)

            # --- Mængdevækst, kendt ved afskæringen (trin 4) ---
            f['mængdevækst_i_år'] = mængdeindeks(mængde, ENHED, SERIE, kendt - 12, kendt)
            f['mængdevækst_3m'] = mængdeindeks(mængde, ENHED, SERIE, tre - 12, tre)
            national = mængdeindeks(mængde_national, ENHED_NATIONAL, 'atc3', tre - 12, tre)
            f['mængdevækst_3m_national'] = f.index.get_level_values('atc3').map(national)

            # --- Andre kandidater, kendt ved afskæringen ---
            f['pristrend_3m'] = pris_ved_afskæring / prisindeks(mængde, ENHED, SERIE, rest - 12, [afskæring - 3])
            pris_national = prisindeks(mængde_national, ENHED_NATIONAL, 'atc3', rest - 12, [afskæring])
            f['prisindeks_national'] = f.index.get_level_values('atc3').map(pris_national)
            trend_national = pris_national / prisindeks(mængde_national, ENHED_NATIONAL, 'atc3', rest - 12, [afskæring - 3])
            f['pristrend_3m_national'] = f.index.get_level_values('atc3').map(trend_national)
            nu = sum_i_perioder(tilskud, SERIE, kendt, ['tilskud', 'omsætning'])
            før = sum_i_perioder(tilskud, SERIE, kendt - 12, ['tilskud', 'omsætning'])
            f['tilskudsandel_ændring'] = (nu['tilskud'] / nu['omsætning']) / (før['tilskud'] / før['omsætning'])
            f['vækst_i_år'] = nu['tilskud'] / før['tilskud'].where(før['tilskud'] > 0)
            antal_nu = produkter[produkter['periode'].isin(tre)].groupby(SERIE)['produktnavn'].nunique()
            antal_før = produkter[produkter['periode'].isin(tre - 12)].groupby(SERIE)['produktnavn'].nunique()
            f['antal_produkter_ændring'] = antal_nu / antal_før
            rest_forrige = sum_i_perioder(tilskud, SERIE, rest - 12, 'tilskud')
            hele_år_forrige = sum_i_perioder(tilskud, SERIE, hele_forrige, 'tilskud')
            f['restandel_forrige_år'] = rest_forrige / hele_år_forrige.where(hele_år_forrige > 0)
            hele_år_før_det = sum_i_perioder(tilskud, SERIE, hele_forrige - 12, 'tilskud')
            f['vækst_forrige_år'] = hele_år_forrige / hele_år_før_det.where(hele_år_før_det > 0)

            f['år'] = år
            f['måned'] = måned
            dele.append(f.reset_index())
    return pd.concat(dele, ignore_index=True)
