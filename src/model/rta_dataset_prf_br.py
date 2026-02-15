# -*- coding: utf-8 -*-
"""RTA (Dataset PRF-BR) - 10% Estratificado, GridSearchCV
   (com seleção de atributos embutida por RandomForest)
"""

# -------------------------------------------------------------------------
# Imports
# -------------------------------------------------------------------------
import pandas as pd
import numpy as np

from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.feature_selection import SelectFromModel
from scipy import sparse as sp
from dython.nominal import associations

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
    errors="ignore"  # ignora se alguma dessas colunas não existir
)

# Correlação das features com a variável alvo (categórica)
# Categórico ↔ Categórico : Thei's U
# Categórico ↔ Numérico: Correlation Ratio
assoc = associations(
    df,
    nominal_columns='auto',
    mark_columns=False,
    plot=False
  )

corr_matrix = assoc['corr']
corr_target = corr_matrix['classificacao_acidente'].sort_values(ascending=False)
print(f"Features mais correlatas com a variável alvo: \n{corr_target}\n")
top_features = corr_target.drop('classificacao_acidente').head(10).index.tolist()
df = df[top_features + ['classificacao_acidente']].copy()
print(f"Top 10 features mais correlacionadas:\n{top_features}\n")

# Trata valores nulos representados como "(null)" (string)
df = df.replace(r"^\s*\(null\)\s*$", np.nan, regex=True)
print(f"Número de valores nulos: \n{df.isnull().sum()}\n")

print(f"Número de valores na coluna classificacao_acidente: \n{df['classificacao_acidente'].value_counts()}\n")

df = df.dropna()  # remove linhas com qualquer NaN restante

# -------------------------------------------------------------------------
# Codificação da variável alvo (classificacao_acidente)
# -------------------------------------------------------------------------
map_class = {
    "Sem Vítimas": 1,
    "Com Vítimas Feridas": 2,
    "Com Vítimas Fatais": 3,
    "Ignorado": 4
}

# Mapeia rótulos textuais para valores numéricos
df["classificacao_acidente"] = df["classificacao_acidente"].map(map_class)
df = df.dropna(subset=["classificacao_acidente"])  # garante que o alvo não tenha NaN
df = df[df["classificacao_acidente"] != 4].copy()

# DataFrame final para modelagem
df_model = df.copy()

X_full = df_model.drop("classificacao_acidente", axis=1)
Y_full = df_model["classificacao_acidente"]

# -------------------------------------------------------------------------
# Amostragem estratificada (10% do dataset original)
# -------------------------------------------------------------------------
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
for _, idx in sss.split(X_full, Y_full):
    X_sample = X_full.iloc[idx].copy()
    Y_sample = Y_full.iloc[idx].copy()

# -------------------------------------------------------------------------
# Divisão em treino / validação / teste
#  - Teste: 20% do sample
#  - Validação: 20% do restante (equivale a 20% de 80% = 16% do sample)
# -------------------------------------------------------------------------
X_temp, X_test, y_temp, y_test = train_test_split(
    X_sample, Y_sample,
    test_size=0.2,
    random_state=42,
    stratify=Y_sample
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,          # 0.25 de X_temp (~0.8) ≈ 0.2 total → validação
    random_state=42,
    stratify=y_temp
)

# -------------------------------------------------------------------------
# Identificação de colunas numéricas e categóricas
# -------------------------------------------------------------------------
numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
nominal_cols = sorted(list(set(X_train.columns) - set(numeric_cols)))

# -------------------------------------------------------------------------
# Transformações comuns (para a maioria dos modelos)
#  - Numéricas: StandardScaler
#  - Categóricas: OneHotEncoder esparso
# -------------------------------------------------------------------------
num_enc_common = ("num", StandardScaler(), numeric_cols)
nom_enc_common = (
    "nom",
    OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=5,
        drop="if_binary",
        sparse_output=True,
        dtype=np.float64
    ),
    nominal_cols
)

trans_common = [num_enc_common, nom_enc_common]

preprocess_common = ColumnTransformer(
    transformers=trans_common,
    remainder="drop",
    sparse_threshold=0.3  # mantém esparso se proporção de esparsidade for alta
)

# -------------------------------------------------------------------------
# Transformações específicas para o MultinomialNB
#  - Numéricas: MinMaxScaler (mantém valores não negativos)
#  - Categóricas: OneHotEncoder igual ao comum
# -------------------------------------------------------------------------
num_enc_nb = ("num", MinMaxScaler(), numeric_cols)
nom_enc_nb = (
    "nom",
    OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=5,
        drop="if_binary",
        sparse_output=True,
        dtype=np.float64
    ),
    nominal_cols
)

preprocess_nb = ColumnTransformer(
    transformers=[num_enc_nb, nom_enc_nb],
    remainder="drop",
    sparse_threshold=0.3
)

# -------------------------------------------------------------------------
# Transformador para converter matrizes esparsas em densas (quando necessário)
# -------------------------------------------------------------------------
to_dense = FunctionTransformer(
    lambda X: X.toarray() if sp.issparse(X) else X
)

# -------------------------------------------------------------------------
# Seletor de atributos embutido (Embedded) usando RandomForest
#  - Será aplicado após o pré-processamento
#  - threshold="median" mantém as features com importância acima da mediana
# -------------------------------------------------------------------------
fs_selector = SelectFromModel(
    RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight='balanced',
        random_state=42
    ),
    threshold="median"
)

# -------------------------------------------------------------------------
# Espaços de busca de hiperparâmetros para cada modelo
# -------------------------------------------------------------------------
decision_tree_params = {
    'model__criterion': ['gini', 'entropy'],
    'model__max_depth': [5, 10, 20, None],
    'model__min_samples_split': [2, 5, 10],
    'model__class_weight': [None, 'balanced']
}

knn_params = {
    'model__n_neighbors': [3, 5, 7],
    'model__weights': ['uniform', 'distance'],
    'model__metric': ['euclidean', 'manhattan']
}

multinomial_nb_params = {
    'model__alpha': [0.1, 0.5, 1.0]
}

random_forest_params = {
    'model__n_estimators': [100, 200, 400],
    'model__max_depth': [10, 20, None],
    'model__min_samples_leaf': [1, 2, 4],
    'model__class_weight': [None, 'balanced']
}

linear_svc_params = {
    'model__C': [0.1, 1, 10],
    'model__tol': [1e-3, 1e-4],
    'model__max_iter': [2000],
    'model__class_weight': [None, 'balanced']
}

logistic_regression_params = {
    'model__penalty': ['l1', 'l2'],
    'model__C': [0.1, 1, 10],
    'model__solver': ['saga'],
    'model__multi_class': ['multinomial'],
    'model__max_iter': [2000],
    'model__class_weight': [None, 'balanced']
}

# -------------------------------------------------------------------------
# Pipelines: pré-processamento + seleção de atributos + modelo
#  - Cada modelo usa o mesmo pré-processamento, exceto o MultinomialNB
# -------------------------------------------------------------------------

pipes = {
    'dt': Pipeline([
        ("prep", preprocess_common),
        ("dense", to_dense),
        ("fs", fs_selector),
        ("model", DecisionTreeClassifier(random_state=42))
    ]),
    'rf': Pipeline([
        ("prep", preprocess_common),
        ("dense", to_dense),
        ("fs", fs_selector),
        ("model", RandomForestClassifier(random_state=42))
    ]),
    'knn': Pipeline([
        ("prep", preprocess_common),
        ("dense", to_dense),
        ("fs", fs_selector),
        ("model", KNeighborsClassifier())
    ]),
    'svc': Pipeline([
        ("prep", preprocess_common),
        ("dense", to_dense),
        ("fs", fs_selector),
        ("model", LinearSVC(random_state=42))
    ]),
    'lr': Pipeline([
        ("prep", preprocess_common),
        ("dense", to_dense),
        ("fs", fs_selector),
        ("model", LogisticRegression())
    ]),
    'nb': Pipeline([
        ("prep", preprocess_nb),
        ("dense", to_dense),
        ("fs", fs_selector),
        ("model", MultinomialNB())
    ]),
}

# Lista de modelos com seus respectivos espaços de hiperparâmetros
modelos = [
    ('dt',  DecisionTreeClassifier(random_state=42),  decision_tree_params),
    ('knn', KNeighborsClassifier(),                   knn_params),
    ('nb',  MultinomialNB(),                          multinomial_nb_params),
    ('rf',  RandomForestClassifier(random_state=42),  random_forest_params),
    ('svc', LinearSVC(random_state=42),               linear_svc_params),
    ('lr',  LogisticRegression(random_state=42),      logistic_regression_params),
]

# -------------------------------------------------------------------------
# Função auxiliar para executar o GridSearchCV
# -------------------------------------------------------------------------
def apply_search(model_used, params, scoring_method, X_fit, y_fit):
    """
    Executa GridSearchCV para um dado modelo (pipeline) e espaço de parâmetros.

    Parâmetros:
        model_used      : Pipeline ou estimador base.
        params          : dicionário de hiperparâmetros (param_grid).
        scoring_method  : métrica de avaliação (ex.: 'f1_micro').
        X_fit, y_fit    : dados de treino.

    Retorna:
        best_estimator_ : melhor modelo encontrado.
        best_params_    : melhor combinação de hiperparâmetros.
        best_score_     : melhor score obtido na validação cruzada.
    """
    search = GridSearchCV(
        estimator=model_used,
        param_grid=params,
        cv=5,
        scoring=scoring_method,
        n_jobs=8
        ,
        verbose=0
    )
    search.fit(X_fit, y_fit)
    return search.best_estimator_, search.best_params_, search.best_score_

# -------------------------------------------------------------------------
# Loop de experimentos: treina todos os modelos e registra métricas
# -------------------------------------------------------------------------
results = []              # lista de dicionários com métricas
best_params = {}          # melhor conjunto de hiperparâmetros por modelo
best_scores = {}          # melhor score de CV por modelo
production_models = {}    # modelos finais (treinados) para produção / ensemble

for nome_mod, _, params in modelos:
    # Pipeline completo (prep + seleção + modelo)
    clf = pipes[nome_mod]

    # Busca de hiperparâmetros com F1-micro
    modelo_treinado, best_p, best_score = apply_search(
        model_used=clf,
        params=params,
        scoring_method="f1_micro",
        X_fit=X_train,
        y_fit=y_train
    )

    # Armazena melhores resultados do GridSearch
    best_params[nome_mod] = best_p
    best_scores[nome_mod] = best_score
    production_models[nome_mod] = modelo_treinado

    # Predições em validação e teste
    y_pred_val = modelo_treinado.predict(X_val)
    y_pred_test = modelo_treinado.predict(X_test)

    # Métricas para o conjunto de validação
    metrics_val = {
        'Model': nome_mod,
        'Set': 'Validation',
        'F1_micro': f1_score(y_val, y_pred_val, average='micro'),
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

    # Adiciona os resultados à lista geral
    results.extend([metrics_val, metrics_test])

# -------------------------------------------------------------------------
# Construção de ensemble (Hard Voting) com os 3 melhores modelos
# -------------------------------------------------------------------------
# Ordena modelos pelo melhor score de validação (GridSearch)
sorted_scores = dict(
    sorted(best_scores.items(), key=lambda item: item[1], reverse=True)
)

# Seleciona os 3 melhores para o ensemble
models_for_ensemble = list(sorted_scores.keys())[:3]

# Cria a lista de estimadores (nome, modelo)
hv_estimators = [(model, production_models[model]) for model in models_for_ensemble]

# Espaço de pesos para o VotingClassifier
hard_voting_params = {
    'voting': ['hard'],
    'weights': [
        (2, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (1, 1, 1)
    ]
}

hard_voting = VotingClassifier(estimators=hv_estimators)

# GridSearch para o ensemble com F1-micro
model_hv, best_p_hv, best_score_hv = apply_search(
    model_used=hard_voting,
    params=hard_voting_params,
    scoring_method='f1_micro',
    X_fit=X_train,
    y_fit=y_train
)

# Salva melhor ensemble
best_params['hv'] = best_p_hv
best_scores['hv'] = best_score_hv
production_models['hv'] = model_hv

# Predições do ensemble em validação e teste
y_pred_val_hv = model_hv.predict(X_val)
y_pred_test_hv = model_hv.predict(X_test)

# Métricas do ensemble - validação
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

# Métricas do ensemble - teste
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

# Adiciona métricas do ensemble aos resultados gerais
results.extend([metrics_val_hv, metrics_test_hv])

# -------------------------------------------------------------------------
# Consolidação e salvamento dos resultados em CSV
# -------------------------------------------------------------------------
print(f"Melhores parâmetros: {best_params}")
results_df = pd.DataFrame(results)
results_df.to_csv("rta_results.csv", index=False)
print("Resultados salvos em 'rta_results.csv'")
