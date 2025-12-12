import pandas as pd
import logging 
import matplotlib
matplotlib.use('Agg')  # Backend non-interactiv pentru a salva graficele fără a le afișa
import matplotlib.pyplot as plt
from io import StringIO

logging.basicConfig(
    filename="exploratory_analysis_output.txt",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("=== Pornit EDA ===")

df = pd.read_csv("buyers_dataset_200.csv")
print(df.head())

# Curățare date
df = df.dropna(subset=["buyers"])

# Umple NaN-urile din coloane numerice cu MEDIANA
num_cols = df.select_dtypes(include="number").columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Umple NaN-urile din coloane text (category, day_of_week) cu "Unknown"
text_cols = df.select_dtypes(include="object").columns
df[text_cols] = df[text_cols].fillna("Unknown")

print(df.shape)
print(df.info())

# Logging statistici importante
logging.info(f"\n=== STATISTICI GENERALE ===\n{df.describe().to_string()}")
logging.info(f"\n=== STATISTICI BUYERS ===\n{df['buyers'].describe().to_string()}")

# Analiza distributiei
df["buyers"].hist(bins=20)
plt.title("Distributie buyers")
plt.xlabel("buyers")
plt.ylabel("Frecventa")
plt.savefig("GraphicAnalysis/distributie_buyers.png")
plt.close()

# Analiza corelatiilor
corr=df.select_dtypes(include="number").corr()
logging.info(f"\n=== CORELATII CU BUYERS ===\n{corr['buyers'].sort_values(ascending=False).to_string()}")

# Analiza Temporala
df["date"]=pd.to_datetime(df["date"])
df.groupby("month")["buyers"].mean().plot(kind="bar")
plt.title("Media buyers pe luna")
plt.xlabel("Luna")
plt.ylabel("Media buyers")
plt.savefig("GraphicAnalysis/media_buyers_pe_luna.png")
plt.close()

# Analiza pe categorii
df.groupby("category")["buyers"].mean().plot(kind="bar")
plt.title("Media buyers pe categorie")
plt.xlabel("Categorie")
plt.ylabel("Media buyers")
plt.savefig("GraphicAnalysis/media_buyers_pe_categorie.png")
plt.close()

# Analiza pe ziua saptamanii
df.groupby("day_of_week")["buyers"].mean().plot(kind="bar")
plt.title("Media buyers pe ziua saptamanii")
plt.xlabel("Ziua saptamanii")
plt.ylabel("Media buyers")
plt.savefig("GraphicAnalysis/media_buyers_pe_ziua_saptamanii.png")
plt.close()

# Analiza pret/cerere
df.plot(x="price", y="buyers", kind="scatter")
plt.title("Scatter plot pret/cerere")
plt.xlabel("Pret")
plt.ylabel("Cerere")
plt.savefig("GraphicAnalysis/scatter_pret_cerere.png")
plt.close()

# Analiza rating/cerere
plt.scatter(df['rating'], df['buyers'], alpha=0.5, color='green')
plt.title("Relația dintre Rating și Numărul de Cumpărători")
plt.xlabel("Rating (Stele)")
plt.ylabel("Număr Cumpărători")
plt.grid(True)
plt.savefig("GraphicAnalysis/scatter_rating_cerere.png")
plt.close()

# Analiza marketing/cerere (Ad Spend)
plt.scatter(df["ad_spend"], df["buyers"])
plt.title("Scatter plot ADS/cerere")
plt.xlabel("Cheltuieli pe ads")
plt.ylabel("Cerere")
plt.savefig("GraphicAnalysis/scatter_marketing_cerere.png")
plt.close()

# Analiza Email Marketing (cu colorare după preț)
plt.figure(figsize=(11, 7))
scatter = plt.scatter(df['email_sends'], df['buyers'], c=df['price'], cmap='viridis', alpha=0.7)
cbar = plt.colorbar(scatter)
cbar.set_label('Prețul Produsului (€/Ron)')
plt.title("De ce eșuează campaniile? (Email vs Vânzări, colorat după Preț)")
plt.xlabel("Volum Email-uri")
plt.ylabel("Număr Cumpărători")
plt.grid(True, alpha=0.3)
plt.savefig("GraphicAnalysis/scatter_email_sends_cerere.png")
plt.close()

logging.info("=== Analiza completă! Graficele salvate în GraphicAnalysis/ ===")


