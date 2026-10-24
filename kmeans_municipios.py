"""K-Means sobre municípios: renda (PIB, PIB per capita, população) x desempenho na OBMEP."""
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def normaliza(s: pd.Series) -> pd.Series:
    """Remove acentos e padroniza caixa/espaços para casar nomes de municípios."""
    return (s.astype(str)
             .map(lambda x: unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode())
             .str.upper().str.strip())


# 1. Carga e junção -----------------------------------------------------------
mun = pd.read_csv("dataset_municipios.csv")
obmep = pd.read_csv("dataset_obmep.csv", sep=";")

for df in (mun, obmep):
    df["MUNICIPIO"] = normaliza(df["MUNICIPIO"])
    df["UF"] = df["UF"].str.upper().str.strip()

# inner: só municípios com ao menos uma medalha; "baixo desempenho" = poucas medalhas, não zero
df = mun.merge(obmep.drop_duplicates(["MUNICIPIO", "UF"]), on=["MUNICIPIO", "UF"], how="inner")
cols_med = [c for c in obmep.columns if c not in ("MUNICIPIO", "UF")]
df[cols_med] = df[cols_med].fillna(0)

df["MEDALHAS_POR_100MIL"] = df["TOTAL_GERAL"] / df["HABITANTES"] * 1e5
df["PCT_PRIVADAS"] = np.where(df["TOTAL_GERAL"] > 0, df["TOTAL_PRIVADAS"] / df["TOTAL_GERAL"], 0)

# 2. Features -----------------------------------------------------------------
# Dois eixos: renda (PIB per capita) e desempenho (medalhas por 100 mil hab.)
features = ["PIB_PER_CAPITA", "MEDALHAS_POR_100MIL"]
X = df[features].copy()
# log1p reduz a assimetria forte (PIB/população/medalhas são muito concentrados)
for c in features:
    X[c] = np.log1p(X[c])
X_scaled = StandardScaler().fit_transform(X)

# 3. Escolha de k (cotovelo + silhouette) -------------------------------------
ks = range(2, 11)
inercia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    inercia.append(km.inertia_)
    sil.append(silhouette_score(X_scaled, km.labels_, sample_size=3000, random_state=42))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inercia, "o-"); ax[0].set(title="Método do cotovelo", xlabel="k", ylabel="Inércia")
ax[1].plot(ks, sil, "o-"); ax[1].set(title="Silhouette", xlabel="k")
plt.tight_layout(); plt.savefig("graficos/kmeans_escolha_k.png", dpi=120); plt.close()

K = 4  # fixo: alta/baixa renda x alto/baixo desempenho
print(f"k fixo = {K} (silhouette k=4: {sil[K - 2]:.3f})")

# 4. Modelo final -------------------------------------------------------------
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X_scaled)
df["CLUSTER"] = km.labels_

# Rótulo de cada cluster: centróide vs. mediana geral em cada eixo (escala original)
med_renda, med_desemp = df["PIB_PER_CAPITA"].median(), df["MEDALHAS_POR_100MIL"].median()
cent = df.groupby("CLUSTER")[["PIB_PER_CAPITA", "MEDALHAS_POR_100MIL"]].median()
rotulos = {c: ("Alta renda" if r.PIB_PER_CAPITA > med_renda else "Baixa renda") + " / " +
              ("alto desempenho" if r.MEDALHAS_POR_100MIL > med_desemp else "baixo desempenho")
           for c, r in cent.iterrows()}
df["GRUPO"] = df["CLUSTER"].map(rotulos)
print(rotulos)

perfil = df.groupby(["CLUSTER", "GRUPO"]).agg(
    municipios=("MUNICIPIO", "count"),
    pib_per_capita_med=("PIB_PER_CAPITA", "median"),
    habitantes_med=("HABITANTES", "median"),
    medalhas_total=("TOTAL_GERAL", "sum"),
    medalhas_100mil_med=("MEDALHAS_POR_100MIL", "median"),
    pct_privadas_med=("PCT_PRIVADAS", "mean"),
).round(2)
print(perfil)

perfil1 = df.groupby(["CLUSTER", "GRUPO"]).agg(
    municipios=("MUNICIPIO", "count"),
    pib_per_capita_min=("PIB_PER_CAPITA", "min"),
    medalhas_100mil_min=("MEDALHAS_POR_100MIL", "min")
).round(2)
print(perfil1)

# 5. Visualização em 2D via PCA -----------------------------------------------
pcs = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
plt.figure(figsize=(8, 6))
sc = plt.scatter(pcs[:, 0], pcs[:, 1], c=df["CLUSTER"], cmap="tab10", s=8, alpha=0.7)
plt.legend(sc.legend_elements()[0], [rotulos[i] for i in sorted(rotulos)], title="Grupo", fontsize=8)
plt.title("Clusters de municípios (K-Means, projeção PCA)")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.tight_layout(); plt.savefig("graficos/kmeans_clusters.png", dpi=120); plt.close()

df.to_csv("resultado_kmeans.csv", index=False)



