import numpy as np
import pandas as pd
from pymongo import MongoClient
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Configurar estilo visual
sns.set_theme(style="whitegrid")
colores_perfil = {
    "SOBRESALIENTES": "#7d12e8",
    "REGULARES": "#11c3da",
    "REZAGADOS": "#bbf11a",
    "RIESGO ACADEMICO": "#c216bf"
}

# PARTE 1: Conexion y Extraccion de Datos

client = MongoClient("mongodb://localhost:27017/")
db = client["universidad"]
coleccion = db["alumnos"]

cursor = coleccion.find()
lista_alumnos = list(cursor)
df_raw = pd.json_normalize(lista_alumnos, sep=".")

print(f"Total de alumnos cargados desde MongoDB: {len(df_raw)}")

# PARTE 2: Construccion del DataFrame de Trabajo
df_ml = pd.DataFrame()

# Columnas de Identidad
df_ml["nombre"] = df_raw["datos_personales.nombre"]
df_ml["apellido"] = df_raw["datos_personales.apellido_paterno"]
df_ml["carrera"] = df_raw["perfil_academico.descripcion_carrera"]
df_ml["centro"] = df_raw["perfil_academico.centro"]
df_ml["estatus"] = df_raw["perfil_academico.estatus"]

# Features Directas
df_ml["promedio"] = df_raw["rendimiento.promedio"]
df_ml["avance"] = df_raw["rendimiento.avance_porcentual"]
df_ml["creditos"] = df_raw["rendimiento.creditos_obtenidos"]
df_ml["prob_reprobacion"] = df_raw["features_ml.probabilidad_reprobacion"]

# Features Calculadas desde el historial_academico
def calcular_metricas_historial(historial):
    if not isinstance(historial, list) or len(historial) == 0:
        return pd.Series([0, 0, 0, 0.0, 0.0])
    
    aprobadas = sum(ciclo.get("materias_aprobadas", 0) for ciclo in historial)
    reprobadas = sum(ciclo.get("materias_reprobadas", 0) for ciclo in historial)
    ciclos = len(historial)
    
    promedios_ciclo = [ciclo.get("promedio", 0) for ciclo in historial if "promedio" in ciclo]
    desviacion = np.std(promedios_ciclo) if promedios_ciclo else 0.0
    
    # Formula de eficiencia para evitar division por cero
    eficiencia = (aprobadas / (aprobadas + reprobadas + 1e-5)) * 100
    
    return pd.Series([aprobadas, reprobadas, ciclos, desviacion, eficiencia])

df_ml[
    ["materias_aprobadas", "materias_reprobadas", "ciclos_cursados", "desviacion_promedio", "eficiencia"]
] = df_raw["historial_academico"].apply(calcular_metricas_historial)

# PARTE 3: Selección de Features para el Modelo
features = [
    "promedio", "avance", "prob_reprobacion", 
    "materias_reprobadas", "eficiencia", 
    "desviacion_promedio", "ciclos_cursados"
]
print(f" Features seleccionadas para K-Means ({len(features)}): {features}")

# PARTE 4: Preprocesamiento
scaler = StandardScaler()
X = scaler.fit_transform(df_ml[features])

# PARTE 5: Modelo K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_ml["cluster"] = kmeans.fit_predict(X)

# PARTE 6: Reduccion de Dimensionalidad con PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
df_ml["pca_1"] = X_pca[:, 0]
df_ml["pca_2"] = X_pca[:, 1]

print(f" Varianza explicada por PC1: {pca.explained_variance_ratio_[0]*100:.1f}%")
print(f" Varianza explicada por PC2: {pca.explained_variance_ratio_[1]*100:.1f}%")
print(f" Varianza retenida total: {np.sum(pca.explained_variance_ratio_)*100:.1f}%")

# PARTE 7: Interpretacion de Clusters y Perfilamiento
# Analizamos los centroides empiricos para el mapeo automatico
resumen_clusters = df_ml.groupby("cluster")[features].mean()

def asignar_perfil(row):
    # Logica basada en las desviaciones relativas observadas en los datos
    if row["promedio"] >= 90 and row["eficiencia"] >= 90:
        return "SOBRESALIENTES"
    elif row["prob_reprobacion"] > 0.60 or row["eficiencia"] < 40:
        return "RIESGO ACADEMICO"
    elif row["avance"] < 40 and row["materias_reprobadas"] > 5:
        return "REZAGADOS"
    else:
        return "REGULARES"

# Mapeamos dinamicamente segun el comportamiento del cluster
mapeo_cluster_perfil = resumen_clusters.apply(asignar_perfil, axis=1).to_dict()
df_ml["perfil"] = df_ml["cluster"].map(mapeo_cluster_perfil)

print("\n Distribución final por Perfil:")
print(df_ml["perfil"].value_counts())

# PARTE 8: VISUALIZACIÓN DE RESULTADOS
orden_perfiles = ["SOBRESALIENTES", "REGULARES", "REZAGADOS", "RIESGO ACADEMICO"]

# GRÁFICA 1: Distribución de Alumnos por Perfil (Bar Chart)
plt.figure(figsize=(10, 6))
ax = sns.countplot(
    data=df_ml, 
    x="perfil", 
    palette=colores_perfil, 
    order=orden_perfiles
)
plt.title("Distribución de Alumnos por Perfil Académico", fontsize=14, fontweight="bold")
plt.xlabel("Perfil", fontsize=12)
plt.ylabel("Cantidad de Alumnos", fontsize=12)

# Agregar las etiquetas de texto encima de las barras
for container in ax.containers:
    ax.bar_label(container, fontsize=12)

plt.tight_layout()
plt.show()

# GRÁFICA 2: Vista 2D Cruda (Avance vs Promedio)
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df_ml, 
    x="avance", 
    y="promedio", 
    hue="perfil", 
    palette=colores_perfil, 
    hue_order=orden_perfiles,
    alpha=0.6, 
    edgecolor="w"
)
plt.title("Vista 2D Cruda: Avance Porcentual vs Promedio\n(Nota la sobreposición causada por dimensiones ocultas)", fontsize=14, fontweight="bold")
plt.xlabel("Avance Porcentual (%)", fontsize=12)
plt.ylabel("Promedio General", fontsize=12)
plt.legend(title="Perfil Detectado", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# GRÁFICA 3: Vista Multidimensional (PCA)
var_pc1 = pca.explained_variance_ratio_[0] * 100
var_pc2 = pca.explained_variance_ratio_[1] * 100
var_total = var_pc1 + var_pc2

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df_ml, 
    x="pca_1", 
    y="pca_2", 
    hue="perfil", 
    palette=colores_perfil, 
    hue_order=orden_perfiles,
    alpha=0.6, 
    edgecolor="w"
)
plt.title(f"Vista Multidimensional PCA (Varianza explicada: {var_total:.1f}%)\nAsí es como K-Means separa realmente a los estudiantes", fontsize=14, fontweight="bold")
plt.xlabel(f"Componente Principal 1 ({var_pc1:.1f}%)", fontsize=12)
plt.ylabel(f"Componente Principal 2 ({var_pc2:.1f}%)", fontsize=12)
plt.legend(title="Perfil Detectado", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# GRÁFICA 4: Análisis Estadístico (Boxplots 2x2)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Análisis Estadístico de las Variables Clave por Perfil", fontsize=16, fontweight="bold")

# Boxplot 1: Promedio
sns.boxplot(ax=axes[0, 0], data=df_ml, x="perfil", y="promedio", palette=colores_perfil, order=orden_perfiles)
axes[0, 0].set_title("Promedio General")
axes[0, 0].set_xlabel("")
axes[0, 0].tick_params(axis='x', rotation=15)

# Boxplot 2: Avance
sns.boxplot(ax=axes[0, 1], data=df_ml, x="perfil", y="avance", palette=colores_perfil, order=orden_perfiles)
axes[0, 1].set_title("Avance Porcentual (%)")
axes[0, 1].set_xlabel("")
axes[0, 1].tick_params(axis='x', rotation=15)

# Boxplot 3: Eficiencia
sns.boxplot(ax=axes[1, 0], data=df_ml, x="perfil", y="eficiencia", palette=colores_perfil, order=orden_perfiles)
axes[1, 0].set_title("Eficiencia Académica (%)")
axes[1, 0].set_xlabel("")
axes[1, 0].tick_params(axis='x', rotation=15)

# Boxplot 4: Materias Reprobadas
sns.boxplot(ax=axes[1, 1], data=df_ml, x="perfil", y="materias_reprobadas", palette=colores_perfil, order=orden_perfiles)
axes[1, 1].set_title("Total de Materias Reprobadas")
axes[1, 1].set_xlabel("")
axes[1, 1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.show()
