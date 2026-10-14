import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_parquet(f'data/data_20261007.parquet', columns=['dato', 'tilskud'])

pivot = (
    df.groupby([df['dato'].dt.year.rename('year'),
                df['dato'].dt.month.rename('month')])['tilskud']
      .sum()
      .unstack('year')
      .dropna(axis=1)                  # kun hele år (2026 mangler jul-dec)
)

indeks = pivot / pivot.mean() * 100    # ift. årets gennemsnitsmåned
gennemsnit = indeks.mean(axis=1)

indeks
gennemsnit


fig, ax = plt.subplots(figsize=(16 * 1 / 2.54, 7 * 1 / 2.54), constrained_layout=True)

ax.boxplot(indeks.T.values, widths=0.55, patch_artist=True,
           boxprops=dict(facecolor='0.88', edgecolor='0.2', linewidth=0.8),
           medianprops=dict(color='black', linewidth=1.8, zorder=4),
           whiskerprops=dict(color='0.2', linewidth=0.8),
           capprops=dict(color='0.2', linewidth=0.8),
           flierprops=dict(marker='o', markersize=3.5, markerfacecolor='white', markeredgecolor='0.2'))
ax.axhline(100, color='0.45', linewidth=0.8, zorder=3)
 
ax.set_xticks(range(1, 13))
ax.set_ylabel('Indeks (årets gennemsnit = 100)')
ax.yaxis.grid(True, color='0.9', linewidth=0.5)
ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(axis='x', length=0)

fig.savefig('saeson_boxplot.pdf')             # vektor - brug denne i LaTeX