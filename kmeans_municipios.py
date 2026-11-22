"""Agrupamento de municípios: renda, porte, hierarquia urbana x desempenho na OBMEP.

Pipeline: junção -> variáveis derivadas -> log -> z-score -> PCA -> escolha de k
-> K-Means (modelo principal) -> comparação com GMM / Ward / DBSCAN -> perfil dos grupos.

Dados: planilha de PIB 2023 e medalhas da OBMEP em Dados/. Rode a partir da raiz do repositório.
Complementa o notebook (que explora cenários A/B/C): aqui é uma análise única, com mais variáveis.
"""
import glob
import unicodedata
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
INCLUIR_SEM_MEDALHA = False   # False: só municípios com >=1 medalha (junção inner)
VAR_PCA = 0.85                # variância mínima explicada pelos componentes retidos
K_CANDIDATOS = range(3, 9)    # k=2 só separa grande x pequeno; k>8 não é interpretável
PRIOR_HAB = 10_000            # força do prior (em habitantes) da taxa suavizada
HIERARQUIA = {"CENTRO LOCAL": 1, "CENTRO DE ZONA": 2, "CENTRO SUB-REGIONAL": 3,
              "CAPITAL REGIONAL": 4, "METROPOLE": 5}

# Paleta (skill dataviz): 1 destaque + cinza de contexto; divergente azul <-> laranja
AZUL, LARANJA, CINZA, TEXTO = "#2a78d6", "#eb6834", "#c3c2b7", "#52514e"
DIVERGENTE = LinearSegmentedColormap.from_list("div", [LARANJA, "#f0efec", AZUL])
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": TEXTO, "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO, "ytick.color": TEXTO, "text.color": TEXTO,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.axisbelow": True})


def normaliza(s: pd.Series) -> pd.Series:
    """Remove acentos e padroniza caixa/espaços para casar nomes de municípios."""
    return (s.astype(str)
             .map(lambda x: unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode())
             .str.upper().str.strip())


# 1. Carga e junção -----------------------------------------------------------
Path("graficos").mkdir(exist_ok=True)
# glob: o nome do arquivo de PIB tem um caractere corrompido ("Municбpios") que não deve ser copiado à mão
ARQ_PIB = glob.glob("Dados/PIB dos Munic*base de dados 2010-2023.xlsx")[0]


def carrega_municipios() -> pd.DataFrame:
    """PIB 2023 por município; colunas escolhidas por nome (não por posição). Habitantes = PIB / PIB per capita."""
    raw = pd.read_excel(ARQ_PIB, engine="openpyxl")
    raw = raw[raw["Ano"] == 2023]
    col_pib = next(c for c in raw.columns if c.startswith("Produto Interno Bruto,"))
    col_pc = next(c for c in raw.columns if c.startswith("Produto Interno Bruto per capita"))
    m = pd.DataFrame({
        "ID_MUNICIPIO": raw["Código do Município"].astype(int),
        "REGIAO": normaliza(raw["Nome da Grande Região"]),
        "UF": raw["Sigla da Unidade da Federação"],
        "MUNICIPIO": raw["Nome do Município"],
        "HIERARQUIA_URBANA": normaliza(raw["Hierarquia Urbana (principais categorias)"]),
        "PIB": raw[col_pib].astype(float) * 1000,        # planilha em R$ 1.000
        "PIB_PER_CAPITA": raw[col_pc].astype(float),
    }).reset_index(drop=True)
    m["HABITANTES"] = (m["PIB"] / m["PIB_PER_CAPITA"]).round().astype(int)
    return m


mun = carrega_municipios()
assert len(mun) == 5570 and mun["ID_MUNICIPIO"].is_unique, "base de municípios inesperada"
obmep = pd.read_csv("Dados/dataset_obmep.csv", sep=";", encoding="utf-8-sig") \
    .rename(columns={"SIGLA_UNIDADE_FEDERATIVA": "UF"})
for d in (mun, obmep):
    d["MUNICIPIO"] = normaliza(d["MUNICIPIO"])
    d["UF"] = d["UF"].str.upper().str.strip()
obmep = obmep.drop_duplicates(["MUNICIPIO", "UF"])

cols_med = [c for c in obmep.columns if c not in ("MUNICIPIO", "UF")]
df = mun.merge(obmep, on=["MUNICIPIO", "UF"], how="left" if INCLUIR_SEM_MEDALHA else "inner")
df[cols_med] = df[cols_med].fillna(0)

# a junção não pode perder medalhas silenciosamente
perdidas = obmep["TOTAL_GERAL"].sum() - df["TOTAL_GERAL"].sum()
assert perdidas == 0, f"{perdidas} medalhas sem município correspondente na junção"
print(f"municípios: {len(df)} | medalhas: {int(df['TOTAL_GERAL'].sum())} | "
      f"sem medalha incluídos: {INCLUIR_SEM_MEDALHA}")

# 2. Variáveis derivadas ------------------------------------------------------
df["MEDALHAS_POR_100MIL"] = df["TOTAL_GERAL"] / df["HABITANTES"] * 1e5
# Taxa suavizada (Bayes empírico): município pequeno com 1 medalha tem taxa bruta
# enorme só por causa do denominador; puxamos para a taxa nacional.
taxa_nacional = df["TOTAL_GERAL"].sum() / df["HABITANTES"].sum()
df["MEDALHAS_100MIL_SUAVE"] = (df["TOTAL_GERAL"] + taxa_nacional * PRIOR_HAB) \
    / (df["HABITANTES"] + PRIOR_HAB) * 1e5
df["PCT_PRIVADAS"] = np.where(df["TOTAL_GERAL"] > 0, df["TOTAL_PRIVADAS"] / df["TOTAL_GERAL"], 0)
df["HIERARQUIA_ORD"] = df["HIERARQUIA_URBANA"].map(HIERARQUIA)
assert df["HIERARQUIA_ORD"].notna().all(), "hierarquia urbana desconhecida"
pontos = 3 * (df["PUBLICAS_OURO"] + df["PRIVADAS_OURO"]) + 2 * (df["PUBLICAS_PRATA"] + df["PRIVADAS_PRATA"]) \
    + (df["PUBLICAS_BRONZE"] + df["PRIVADAS_BRONZE"])
# só para o perfil: é ~0 correlacionada com tudo (ruído de municípios com 1 medalha)
df["QUALIDADE_MEDALHAS"] = np.where(df["TOTAL_GERAL"] > 0, pontos / df["TOTAL_GERAL"].replace(0, np.nan), 0)

# 3. Features -> log -> z-score -> PCA ---------------------------------------
# Região/UF ficam fora: servem para interpretar os grupos, não para formá-los.
X = pd.DataFrame({
    "PIB": np.log(df["PIB"]),
    "PIB_PER_CAPITA": np.log(df["PIB_PER_CAPITA"]),
    "HABITANTES": np.log(df["HABITANTES"]),
    "HIERARQUIA_URBANA": df["HIERARQUIA_ORD"],
    "MEDALHAS_100MIL_SUAVE": np.log(df["MEDALHAS_100MIL_SUAVE"]),
    "MEDALHAS_TOTAL": np.log1p(df["TOTAL_GERAL"]),
    "PCT_PRIVADAS": df["PCT_PRIVADAS"],
})
Z = StandardScaler().fit_transform(X)
pca_full = PCA(random_state=SEED).fit(Z)
n_comp = int(np.searchsorted(np.cumsum(pca_full.explained_variance_ratio_), VAR_PCA) + 1)
pca = PCA(n_components=n_comp, random_state=SEED).fit(Z)
P = pca.transform(Z)
print(f"PCA: {n_comp} componentes explicam {pca.explained_variance_ratio_.sum():.1%} da variância")
cargas = pd.DataFrame(pca.components_.T, index=X.columns,
                      columns=[f"PC{i + 1}" for i in range(n_comp)]).round(2)
print(cargas)

# 4. Escolha de k: cotovelo + silhouette + Davies-Bouldin + estabilidade ------
def estabilidade(k, B=15):
    """ARI médio entre o modelo completo e modelos ajustados em reamostras bootstrap."""
    base = KMeans(k, n_init=10, random_state=SEED).fit(P).labels_
    rng = np.random.RandomState(SEED)
    return np.mean([adjusted_rand_score(
        base, KMeans(k, n_init=10, random_state=b).fit(P[rng.choice(len(P), len(P))]).predict(P))
        for b in range(B)])


linhas = []
for k in range(2, 11):
    km = KMeans(k, n_init=10, random_state=SEED).fit(P)
    linhas.append({"k": k, "inercia": km.inertia_,
                   "silhouette": silhouette_score(P, km.labels_),
                   "davies_bouldin": davies_bouldin_score(P, km.labels_),
                   "calinski_harabasz": calinski_harabasz_score(P, km.labels_),
                   "estabilidade_ari": estabilidade(k)})
sel = pd.DataFrame(linhas).set_index("k")
cand = sel.loc[list(K_CANDIDATOS)]
# média dos ranks (1 = melhor); empate -> menor k
rank = (cand["silhouette"].rank(ascending=False) + cand["davies_bouldin"].rank(ascending=True)
        + cand["estabilidade_ari"].rank(ascending=False)) / 3
K = int(rank.sort_values(kind="stable").index[0])
sel["rank_medio"] = rank
print(sel.round(3))
print(f"k escolhido = {K} (silhouette {sel.loc[K, 'silhouette']:.3f}; "
      f"estabilidade {sel.loc[K, 'estabilidade_ari']:.2f})")

fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for a, (col, tit) in zip(ax.ravel(), [("inercia", "Cotovelo (inércia, menor é melhor)"),
                                      ("silhouette", "Silhouette (maior é melhor)"),
                                      ("davies_bouldin", "Davies-Bouldin (menor é melhor)"),
                                      ("estabilidade_ari", "Estabilidade bootstrap (ARI, maior é melhor)")]):
    a.plot(sel.index, sel[col], "o-", color=AZUL, lw=2, ms=6)
    a.axvline(K, color=LARANJA, ls="--", lw=1.5)
    a.set(title=tit, xlabel="k")
    a.title.set_size(10)
ax[0, 0].annotate(f"k = {K}", (K, sel.loc[K, "inercia"]), xytext=(8, 8),
                  textcoords="offset points", color=LARANJA)
plt.tight_layout(); plt.savefig("graficos/kmeans_escolha_k.png", dpi=120); plt.close()

# 5. Modelo principal + algoritmos de comparação ------------------------------
km = KMeans(K, n_init=20, random_state=SEED).fit(P)
df["CLUSTER"] = km.labels_
df["CLUSTER_GMM"] = GaussianMixture(K, n_init=5, random_state=SEED).fit(P).predict(P)
df["CLUSTER_WARD"] = AgglomerativeClustering(K, linkage="ward").fit_predict(P)
# eps do DBSCAN: percentil 90 da distância ao 10º vizinho
dist10 = NearestNeighbors(n_neighbors=10).fit(P).kneighbors(P)[0][:, -1]
df["CLUSTER_DBSCAN"] = DBSCAN(eps=np.percentile(dist10, 90), min_samples=10).fit_predict(P)

comp = []
for nome, col in [("K-Means", "CLUSTER"), ("GMM", "CLUSTER_GMM"),
                  ("Ward", "CLUSTER_WARD"), ("DBSCAN", "CLUSTER_DBSCAN")]:
    lab = df[col].to_numpy()
    ok = lab != -1                       # DBSCAN: -1 = ruído, fora das métricas
    n_cl = len(set(lab[ok]))
    comp.append({"algoritmo": nome, "grupos": n_cl, "ruido_%": round((~ok).mean() * 100, 1),
                 "silhouette": silhouette_score(P[ok], lab[ok]) if n_cl > 1 else np.nan,
                 "davies_bouldin": davies_bouldin_score(P[ok], lab[ok]) if n_cl > 1 else np.nan,
                 "ARI_vs_kmeans": adjusted_rand_score(df["CLUSTER"][ok], lab[ok])})
comp = pd.DataFrame(comp).round(3)
print(comp.to_string(index=False))

# 6. Perfil e rótulos dos grupos ----------------------------------------------
# Rótulo a partir da mediana do z-score de cada eixo (porte, renda, desempenho)
Zdf = pd.DataFrame(Z, columns=X.columns, index=df.index)
zmed = Zdf.groupby(df["CLUSTER"]).median()


def nivel(z, baixo, medio, alto, lim=0.5):
    return alto if z > lim else baixo if z < -lim else medio


pct_priv = df.groupby("CLUSTER")["PCT_PRIVADAS"].mean()
rotulos = {c: f"G{c}: porte {nivel(r.HABITANTES, 'pequeno', 'médio', 'grande')}, "
              f"renda {nivel(r.PIB_PER_CAPITA, 'baixa', 'média', 'alta')}, "
              f"desempenho {nivel(r.MEDALHAS_100MIL_SUAVE, 'baixo', 'médio', 'alto')}"
              + (", maioria de medalhas de escolas privadas" if pct_priv[c] >= 0.5 else "")
           for c, r in zmed.iterrows()}
# o prefixo "G{c}" já garante unicidade; o resto é descrição, e pode repetir entre grupos
df["GRUPO"] = df["CLUSTER"].map(rotulos)

perfil = df.groupby("CLUSTER").agg(
    municipios=("MUNICIPIO", "count"),
    habitantes_med=("HABITANTES", "median"),
    pib_per_capita_med=("PIB_PER_CAPITA", "median"),
    hierarquia_med=("HIERARQUIA_ORD", "median"),
    medalhas_total=("TOTAL_GERAL", "sum"),
    medalhas_por_municipio_med=("TOTAL_GERAL", "median"),
    medalhas_100mil_bruta_med=("MEDALHAS_POR_100MIL", "median"),
    medalhas_100mil_suave_med=("MEDALHAS_100MIL_SUAVE", "median"),
    pct_privadas_media=("PCT_PRIVADAS", "mean"),
    pct_1_medalha=("TOTAL_GERAL", lambda s: (s == 1).mean()),
).round(2)
perfil["regiao_predominante"] = df.groupby("CLUSTER")["REGIAO"].agg(lambda s: s.value_counts().index[0])
perfil["pct_regiao_predominante"] = df.groupby("CLUSTER")["REGIAO"].agg(
    lambda s: s.value_counts(normalize=True).iloc[0]).round(2)
perfil.insert(0, "grupo", pd.Series(rotulos))
print(perfil.to_string())
print(pd.crosstab(df["GRUPO"], df["REGIAO"]))

# 7. Gráficos -----------------------------------------------------------------
# 7a. Dispersão PC1 x PC2: um painel por grupo (destaque azul sobre os demais em cinza)
n_col = min(K, 3); n_lin = int(np.ceil(K / n_col))
fig, ax = plt.subplots(n_lin, n_col, figsize=(4.2 * n_col, 3.8 * n_lin), sharex=True, sharey=True, squeeze=False)
var = pca.explained_variance_ratio_
for c, a in zip(range(K), ax.ravel()):
    m = (df["CLUSTER"] == c).to_numpy()
    a.scatter(P[~m, 0], P[~m, 1], s=6, color=CINZA, alpha=0.5, linewidths=0)
    a.scatter(P[m, 0], P[m, 1], s=10, color=AZUL, alpha=0.8, linewidths=0)
    a.set_title(rotulos[c].replace(": ", "\n").replace(", ", "\n") + f"\n(n = {m.sum()})", fontsize=8.5)
for a in ax.ravel()[K:]:
    a.axis("off")
for a in ax[-1]:
    a.set_xlabel(f"PC1 ({var[0]:.0%})")
for a in ax[:, 0]:
    a.set_ylabel(f"PC2 ({var[1]:.0%})")
fig.suptitle("Grupos de municípios (K-Means no espaço PCA)", fontsize=11)
plt.tight_layout(); plt.savefig("graficos/kmeans_clusters.png", dpi=120); plt.close()

# 7b. Mapa de calor do perfil: mediana do z-score de cada variável por grupo
fig, a = plt.subplots(figsize=(9, 1.0 + 0.8 * K))
lim = np.abs(zmed.to_numpy()).max()
im = a.imshow(zmed.to_numpy(), cmap=DIVERGENTE, vmin=-lim, vmax=lim, aspect="auto")
a.set_xticks(range(len(X.columns)), [c.replace("_", "\n") for c in X.columns], fontsize=8)
a.set_yticks(range(K), [rotulos[c].split(": ")[0] + " (n=" + str((df["CLUSTER"] == c).sum()) + ")" for c in range(K)])
for i in range(K):
    for j in range(len(X.columns)):
        a.text(j, i, f"{zmed.iloc[i, j]:+.1f}", ha="center", va="center", fontsize=9, color="#0b0b0b")
a.grid(False); a.spines[:].set_visible(False)
fig.colorbar(im, ax=a, label="mediana do z-score (acima/abaixo da média nacional)")
a.set_title("Perfil de cada grupo", fontsize=11)
plt.tight_layout(); plt.savefig("graficos/kmeans_perfil_grupos.png", dpi=120); plt.close()

# 8. Saídas -------------------------------------------------------------------
for i in range(n_comp):
    df[f"PC{i + 1}"] = P[:, i]
df.to_csv("resultado_kmeans.csv", index=False)
perfil.to_csv("perfil_grupos.csv")
sel.round(4).to_csv("selecao_k.csv")
comp.to_csv("comparacao_algoritmos.csv", index=False)
