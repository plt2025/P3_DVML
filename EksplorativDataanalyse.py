import pandas as pd
import matplotlib.pyplot as plt

fil = "medicintilskud-juni-2026-udgivet-08092026.xlsx"

df = pd.read_excel(
    fil,
    sheet_name="Tabel 4A - Distributor, Danmark",
    header=6
)

nord = df.loc[df["Område"] == "Region Nordjylland"].copy()
nord["Dato"] = pd.to_datetime(
    dict(year=nord["År"], month=nord["Måned"], day=1)
)
nord = nord.sort_values("Dato")

udgift = "Regionale udgifter til medicintilskud, kr."

plt.figure(figsize=(11, 5))
plt.plot(nord["Dato"], nord[udgift] / 1_000_000)
plt.title("Månedlige udgifter til medicintilskud – Region Nordjylland")
plt.xlabel("Måned")
plt.ylabel("Udgifter (mio. kr.)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()