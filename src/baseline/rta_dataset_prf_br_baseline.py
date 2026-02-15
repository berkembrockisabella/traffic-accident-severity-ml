# -*- coding: utf-8 -*-
"""RTA (Dataset PRF-BR) - Baseline sem pré-processamento avançado
   (sem GridSearch, sem seleção de atributos, sem SMOTE)
"""

# -------------------------------------------------------------------------
# Imports
# -------------------------------------------------------------------------
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

# -------------------------------------------------------------------------
# Leitura e preparação inicial do dataset
# -------------------------------------------------------------------------
df = pd.read_csv("datatran20142024.csv")

# Remove colunas que não serão usadas (IDs, contagens de vítimas, etc.)
df = df.drop(
    columns=[
        "id", "mortos", "feridos_leves", "feridos_graves", "ilesos",
        "ignorados", "feridos", "tipo_acidente"
    ],
    errors="ignore"
)

# Trata valores nulos representados como "(null)" (string)
df = df.replace(r"^\s*\(null\)\s*$", np.nan, regex=True)

print(f"Número de valores nulos (antes do dropna):\n{df.isnull().sum()}\n")
print(
    "Número de valores na coluna classificacao_acidente (antes do dropna):\n",
    df["classificacao_acidente"].value_counts(),
    "\n"
)

# Remove linhas com qualquer NaN
df = df.dropna()

# -------------------------------------------------------------------------
# Codificação da variável alvo (classificacao_acidente)
# -------------------------------------------------------------------------
map_class = {
    "Sem Vítimas": 1,
    "Com Vítimas Feridas": 2,
    "Com Vítimas Fatais": 3,
    "Ignorado": 4
}

df["classificacao_acidente"] = df["classificacao_acidente"].map(map_class)

# Garante que o alvo não tenha NaN e remove a classe 'Ignorado'
df = df.dropna(subset=["classificacao_acidente"])
df = df[df["classificacao_acidente"] != 4].copy()

# DataFrame final para modelagem
df_model = df.copy()

# Usa apenas colunas numéricas como features
X_full = df_model.drop("classificacao_acidente", axis=1)
X_full = X_full.select_dtypes(include=[np.number])  # garante só numéricas

Y_full = df_model["classificacao_acidente"].astype(int)

print(f"Shape final de X_full: {X_full.shape}")
print("Distribuição de classes em Y_full:\n", Y_full.value_counts(normalize=True), "\n")

# -------------------------------------------------------------------------
# Amostragem estratificada (10% do dataset original)
# -------------------------------------------------------------------------
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)

for _, idx in sss.split(X_full, Y_full):
    X_sample = X_full.iloc[idx].copy()
    Y_sample = Y_full.iloc[idx].copy()

print(f"[Sample] Shape de X_sample: {X_sample.shape}")
print("[Sample] Distribuição de classes em Y_sample:\n",
      Y_sample.value_counts(normalize=True), "\n")

# -------------------------------------------------------------------------
# Divisão em treino / validação / teste
#  - Teste: 20% do sample
#  - Validação: 20% do restante (equivale a 16% do sample)
# -------------------------------------------------------------------------
X_temp, X_test, y_temp, y_test = train_test_split(
    X_sample, Y_sample,
    test_size=0.2,
    random_state=42,
    stratify=Y_sample
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,  # 0.25 de X_temp (~0.8) ≈ 0.2 total → validação
    random_state=42,
    stratify=y_temp
)

print(f"Treino: {X_train.shape}, Validação: {X_val.shape}, Teste: {X_test.shape}")

# -------------------------------------------------------------------------
# Modelos (sem GridSearch, usando hiperparâmetros padrão razoáveis)
# -------------------------------------------------------------------------
modelos = {
    'dt':  DecisionTreeClassifier(random_state=42),
    'knn': KNeighborsClassifier(),
    'nb':  MultinomialNB(),  # dataset só com valores não negativos
    'rf':  RandomForestClassifier(random_state=42, n_jobs=-1),
    'svc': LinearSVC(random_state=42, max_iter=10000),
    'lr':  LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1)
}

# -------------------------------------------------------------------------
# Loop de experimentos: treina todos os modelos e registra métricas
# -------------------------------------------------------------------------
results = []            # lista de dicionários com métricas
production_models = {}  # modelos finais (treinados) para ensemble
best_scores = {}        # F1_micro na validação para cada modelo

for nome_mod, clf in modelos.items():
    print(f"\nTreinando modelo: {nome_mod}")

    # Treino direto (sem GridSearch, sem pipeline)
    clf.fit(X_train, y_train)

    # Guarda o modelo treinado
    production_models[nome_mod] = clf

    # Predições em validação e teste
    y_pred_val = clf.predict(X_val)
    y_pred_test = clf.predict(X_test)

    # F1_micro da validação para seleção posterior do ensemble
    f1_val_micro = f1_score(y_val, y_pred_val, average='micro')
    best_scores[nome_mod] = f1_val_micro

    # Métricas para o conjunto de validação
    metrics_val = {
        'Model': nome_mod,
        'Set': 'Validation',
        'F1_micro': f1_val_micro,
        'F1_macro': f1_score(y_val, y_pred_val, average='macro'),
        'Precision_micro': precision_score(y_val, y_pred_val, average='micro'),
        'Precision_macro': precision_score(y_val, y_pred_val, average='macro'),
        'Recall_micro': recall_score(y_val, y_pred_val, average='micro'),
        'Recall_macro': recall_score(y_val, y_pred_val, average='macro')
    }

    # Métricas para o conjunto de teste
    metrics_test = {
        'Model': nome_mod,
        'Set': 'Test',
        'F1_micro': f1_score(y_test, y_pred_test, average='micro'),
        'F1_macro': f1_score(y_test, y_pred_test, average='macro'),
        'Precision_micro': precision_score(y_test, y_pred_test, average='micro'),
        'Precision_macro': precision_score(y_test, y_pred_test, average='macro'),
        'Recall_micro': recall_score(y_test, y_pred_test, average='micro'),
        'Recall_macro': recall_score(y_test, y_pred_test, average='macro')
    }

    results.extend([metrics_val, metrics_test])

# -------------------------------------------------------------------------
# Construção de ensemble (Hard Voting) com os 3 melhores modelos (validação)
# -------------------------------------------------------------------------
sorted_scores = dict(
    sorted(best_scores.items(), key=lambda item: item[1], reverse=True)
)

models_for_ensemble = list(sorted_scores.keys())[:3]
print("\nModelos selecionados para o Hard Voting:", models_for_ensemble)

hv_estimators = [(model, production_models[model]) for model in models_for_ensemble]

hard_voting = VotingClassifier(estimators=hv_estimators, voting='hard')

hard_voting.fit(X_train, y_train)

production_models['hv'] = hard_voting

y_pred_val_hv = hard_voting.predict(X_val)
y_pred_test_hv = hard_voting.predict(X_test)

best_scores['hv'] = f1_score(y_val, y_pred_val_hv, average='micro')

metrics_val_hv = {
    'Model': 'hv',
    'Set': 'Validation',
    'F1_micro': f1_score(y_val, y_pred_val_hv, average='micro'),
    'F1_macro': f1_score(y_val, y_pred_val_hv, average='macro'),
    'Precision_micro': precision_score(y_val, y_pred_val_hv, average='micro'),
    'Precision_macro': precision_score(y_val, y_pred_val_hv, average='macro'),
    'Recall_micro': recall_score(y_val, y_pred_val_hv, average='micro'),
    'Recall_macro': recall_score(y_val, y_pred_val_hv, average='macro')
}

metrics_test_hv = {
    'Model': 'hv',
    'Set': 'Test',
    'F1_micro': f1_score(y_test, y_pred_test_hv, average='micro'),
    'F1_macro': f1_score(y_test, y_pred_test_hv, average='macro'),
    'Precision_micro': precision_score(y_test, y_pred_test_hv, average='micro'),
    'Precision_macro': precision_score(y_test, y_pred_test_hv, average='macro'),
    'Recall_micro': recall_score(y_test, y_pred_test_hv, average='micro'),
    'Recall_macro': recall_score(y_test, y_pred_test_hv, average='macro')
}

results.extend([metrics_val_hv, metrics_test_hv])

# -------------------------------------------------------------------------
# Consolidação e salvamento dos resultados em CSV
# -------------------------------------------------------------------------
results_df = pd.DataFrame(results)
results_df.to_csv("rta_results_baseline.csv", index=False)
print("\nResultados salvos em 'rta_results_baseline.csv'")
