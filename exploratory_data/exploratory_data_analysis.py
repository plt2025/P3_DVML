# Tabel 3B fra medicintilskud
# Data cleaning
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt


# Henter filen fra Downloads
fil = Path.home() / "Downloads" / "medicintilskud_cleaned.parquet"

df = pd.read_parquet(fil)

# Vis alle kolonner
pd.set_option("display.max_columns", None) # Ingen grænse for antallet af kolonner Pandas må vise
pd.set_option("display.width", None) # Ingen grænse for den samlede skærmbredde

# -----------------------------------
# Find numeriske kolonner
# -----------------------------------

numerical_columns = df.select_dtypes(include="number").columns

# Vælg 12 numeriske kolonner
selected_columns = numerical_columns[:12]

print("De 12 valgte kolonner:")
print(selected_columns.tolist())


# -----------------------------------
# Aggreger data
# -----------------------------------

antal_grupper = 1000

gruppe = pd.qcut(
    range(len(df)),
    q=antal_grupper,
    labels=False
)

df_aggregated = (
    df[selected_columns]
    .groupby(gruppe)
    .mean()
)


# -----------------------------------
# Scatterplot matrix
# -----------------------------------

axes = pd.plotting.scatter_matrix(
    df_aggregated,
    figsize=(25, 25),
    diagonal="hist",
    alpha=0.35,
    grid=False
)


# -----------------------------------
# Gør labels mere læselige
# -----------------------------------

for i, ax_row in enumerate(axes):
    for j, ax in enumerate(ax_row):

        # Fjern labels inde i matrixen
        if i != len(axes) - 1:
            ax.set_xlabel("")

        if j != 0:
            ax.set_ylabel("")

        # Mindre tick labels
        ax.tick_params(
            axis="both",
            labelsize=7
        )


# -----------------------------------
# Kolonnenavne nederst
# -----------------------------------

for i, ax in enumerate(axes[-1, :]):

    ax.set_xlabel(
        selected_columns[i],
        fontsize=10,
        rotation=45,
        ha="right",
        labelpad=15
    )


# -----------------------------------
# Kolonnenavne i venstre side
# -----------------------------------

for i, ax in enumerate(axes[:, 0]):

    ax.set_ylabel(
        selected_columns[i],
        fontsize=10,
        rotation=0,
        ha="right",
        va="center",
        labelpad=50
    )


# -----------------------------------
# Mere plads mellem plots
# -----------------------------------

plt.subplots_adjust(
    left=0.18,
    bottom=0.18,
    right=0.98,
    top=0.98,
    wspace=0.15,
    hspace=0.15
)

plt.show()

categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

print(categorical_columns)

udgifter_pr_område = (
    df.groupby("område")["regionale udgifter til medicintilskud, kr. pr. indbygger"]
      .sum()
      .sort_values(ascending=False)
)

udgifter_pr_område.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.xlabel("Område")
plt.ylabel("Regionale udgifter til medicintilskud, kr. pr. indbygger")
plt.title("Regionale udgifter til medicintilskud fordelt på område")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

udgifter = (
    df.groupby("område")["regionale udgifter til medicintilskud, kr."]
      .sum()
      .sort_values(ascending=False)
)

udgifter.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Samlede regionale udgifter til medicintilskud pr. område")
plt.xlabel("Område")
plt.ylabel("Udgifter, kr.")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

omsætning = (
    df.groupby("område")["omsætning, kr."]
      .sum()
      .sort_values(ascending=False)
)

omsætning.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Samlet omsætning pr. område")
plt.xlabel("Område")
plt.ylabel("Omsætning, kr.")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

egenbetaling = (
    df.groupby("område")["egenbetaling, kr."]
      .sum()
      .sort_values(ascending=False)
)

egenbetaling.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Samlet egenbetaling pr. område")
plt.xlabel("Område")
plt.ylabel("Egenbetaling, kr.")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

mængdesalg = (
    df.groupby("område")["mængdesalg"]
      .sum()
      .sort_values(ascending=False)
)

mængdesalg.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Samlet mængdesalg pr. område")
plt.xlabel("Område")
plt.ylabel("Mængdesalg")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

gennemsnitspris = (
    df.groupby("område")["pris, kr. pr. solgt enhed"]
      .mean()
      .sort_values(ascending=False)
)

gennemsnitspris.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Gennemsnitlig pris pr. område")
plt.xlabel("Område")
plt.ylabel("Pris, kr. pr. solgt enhed")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

område_oversigt = df.groupby("område").agg(
    samlede_udgifter=("regionale udgifter til medicintilskud, kr.", "sum"),
    omsætning=("omsætning, kr.", "sum"),
    egenbetaling=("egenbetaling, kr.", "sum"),
    mængdesalg=("mængdesalg", "sum"),
    gennemsnitspris=("pris, kr. pr. solgt enhed", "mean")
)

print(område_oversigt)

nordjylland = df[df["område"] == "Region Nordjylland"]

print(
    nordjylland[
        nordjylland["pris, kr. pr. solgt enhed"] < 0
    ][
        ["pris, kr. pr. solgt enhed", "mængdesalg", "omsætning, kr."]
    ]
)
