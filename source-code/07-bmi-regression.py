
"""
BMI REGRESSION MODEL COMPARISON

Models:
    1. Elastic Net + SelectKBest
    2. PCA + Linear Regression
    3. K-Nearest Neighbors Regression

Evaluation:
    - 5-fold cross-validation
    - Negative Mean Squared Error for GridSearchCV
    - Training MSE
    - Held-out test MSE

Outlier rule:
    Exclude BMI > 60 before train/test splitting.

"""

from pathlib import Path

import health
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.decomposition import PCA
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, GradientBoostingRegressor

from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error


# ============================================================
# 1. SETTINGS
# ============================================================

RANDOM_STATE = 491
TEST_SIZE = 0.20
MAX_BMI = 60

# Parallelize GridSearchCV.
N_JOBS = -1


# ============================================================
# 2. LOAD DATA
# ============================================================

df = health.load()["health_indicators"].copy()
df.columns = df.columns.str.lower()

print("\n========== DATASET OVERVIEW ==========")

print("Original shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False))

# ============================================================
# 3. DEFINE TARGET AND PREDICTORS
# ============================================================

TARGET = "bmi"

numeric_features = [
    "age",
    "income",
    "physactivity",
    "fruits",
    "veggies",
]

ordinal_features = [
    "education",
    "genhlth",
]

binary_features = [
    "sex",
    "smoker",
    "hvyalcoholconsump",
    "highbp",
    "highchol",
]

FEATURES = (
    numeric_features
    + ordinal_features
    + binary_features
)

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df[required_columns].copy()


# ============================================================
# 4. VALIDATE AND REMOVE EXTREME BMI OUTLIERS
# ============================================================

print("\n========== BMI DISTRIBUTION BEFORE CLEANING ==========")

print(df[TARGET].describe(percentiles=[0.25, 0.50, 0.75]))

# Remove missing and impossible BMI responses.
before_cleaning = len(df)

df = df.dropna(subset=[TARGET]).copy()

df = df[df[TARGET] > 0].copy()

# Conservative extreme-outlier exclusion.
extreme_outliers = df[TARGET] > MAX_BMI

print("\nExtreme BMI observations above", MAX_BMI, ":",
      extreme_outliers.sum())

df = df.loc[~extreme_outliers].copy()

print("Rows before cleaning:", before_cleaning)
print("Rows after cleaning:", len(df))
print("Rows removed:", before_cleaning - len(df))

print("\n========== BMI DISTRIBUTION AFTER CLEANING ==========")
print(df[TARGET].describe(percentiles=[0.25, 0.50, 0.75]))


# ============================================================
# 5. CONVERT BINARY CATEGORICAL VARIABLES
# ============================================================

for col in binary_features:
    df[col] = df[col].replace({0: "No", 1: "Yes"})


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=TEST_SIZE,
    random_state=RANDOM_STATE, shuffle=True)

X_train_small, _, y_train_small, _ = train_test_split(X_train, y_train, train_size=25000, 
                                                      random_state=RANDOM_STATE)

print("\n========== TRAIN / TEST SPLIT ==========")

print("Training observations:", len(X_train))
print("Test observations:", len(X_test))

print("\nTraining BMI summary:")
print(y_train.describe())

# ============================================================
# 7. PREPROCESSING
# ============================================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

ordinal_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

binary_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="if_binary",
        handle_unknown="ignore",
    )),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("ordinal", ordinal_transformer, ordinal_features),
        ("binary", binary_transformer, binary_features),
    ],
    remainder="drop",
    sparse_threshold=0,
)

tree_numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

tree_categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="if_binary",
        handle_unknown="ignore"
    ))
])

tree_ordinal_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
])

tree_preprocessor = ColumnTransformer([
    ("numeric", tree_numeric_transformer, numeric_features),
     ("ordinal", tree_ordinal_transformer, ordinal_features),
    ("categorical", tree_categorical_transformer, binary_features)
])


# ============================================================
# 8. CROSS-VALIDATION SETTINGS
# ============================================================

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

SCORING = "neg_mean_squared_error"


# ============================================================
# 9. MODEL 1: ELASTIC NET + FEATURE SELECTION
# ============================================================

elastic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("feature_selection", SelectKBest(score_func=f_regression)),
    ("model", ElasticNet(max_iter=20000, random_state=RANDOM_STATE,)),
])

elastic_grid = {
    "feature_selection__k": [5, 8, 10, "all"],
    "model__alpha": [0.001, 0.01, 0.1, 1, 10],
    "model__l1_ratio": [0.1, 0.5, 0.9, 1.0],}

elastic_search = GridSearchCV(estimator=elastic_pipeline, param_grid=elastic_grid, 
                              scoring=SCORING, cv=cv, n_jobs=N_JOBS, refit=True, verbose=1,)

print("\n========== MODEL 1: ELASTIC NET ==========")

elastic_search.fit(X_train_small, y_train_small)
best_elastic = elastic_search.best_estimator_

elastic_train_pred = best_elastic.predict(X_train_small)
elastic_test_pred = best_elastic.predict(X_test)

elastic_train_mse = mean_squared_error(y_train_small, elastic_train_pred)

elastic_test_mse = mean_squared_error(y_test, elastic_test_pred,)

elastic_cv_mse = -elastic_search.best_score_

print("\nBest hyperparameters:")
print(elastic_search.best_params_)

print(f"Mean CV MSE: {elastic_cv_mse:.4f}")
print(f"Training MSE: {elastic_train_mse:.4f}")
print(f"Test MSE: {elastic_test_mse:.4f}")


# ============================================================
# 10. MODEL 2: PCA + LINEAR REGRESSION
# ============================================================

pca_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("pca", PCA(svd_solver="full")),
    ("model", LinearRegression())])

pca_grid = {"pca__n_components": [0.80, 0.90, 0.95, 0.99],}

pca_search = GridSearchCV(estimator=pca_pipeline, param_grid=pca_grid, scoring=SCORING,
                          cv=cv, n_jobs=N_JOBS, refit=True, verbose=1,)

print("\n========== MODEL 2: PCA + LINEAR REGRESSION ==========")

pca_search.fit(X_train_small, y_train_small)
best_pca = pca_search.best_estimator_

pca_train_pred = best_pca.predict(X_train_small)
pca_test_pred = best_pca.predict(X_test)

pca_train_mse = mean_squared_error(y_train_small, pca_train_pred,)
pca_test_mse = mean_squared_error(y_test, pca_test_pred,)

pca_cv_mse = -pca_search.best_score_

print("\nBest hyperparameters:")
print(pca_search.best_params_)

print(f"Mean CV MSE: {pca_cv_mse:.4f}")
print(f"Training MSE: {pca_train_mse:.4f}")
print(f"Test MSE: {pca_test_mse:.4f}")


# ============================================================
# 11. MODEL 3: K-NEAREST NEIGHBORS REGRESSION
# ============================================================

knn_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", KNeighborsRegressor()),])

knn_grid = {"model__n_neighbors": [3, 5, 7, 11, 15, 21, 31],}

knn_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=knn_grid,
    scoring=SCORING,
    cv=cv,
    n_jobs=N_JOBS,
    refit=True,
    verbose=1,
)

print("\n========== MODEL 3: KNN REGRESSION ==========")

knn_search.fit(X_train_small, y_train_small)

best_knn = knn_search.best_estimator_

knn_train_pred = best_knn.predict(X_train_small)
knn_test_pred = best_knn.predict(X_test)

knn_train_mse = mean_squared_error(y_train_small, knn_train_pred,)

knn_test_mse = mean_squared_error(y_test, knn_test_pred,)

knn_cv_mse = -knn_search.best_score_

print("\nBest hyperparameters:")
print(knn_search.best_params_)

print(f"Mean CV MSE: {knn_cv_mse:.4f}")
print(f"Training MSE: {knn_train_mse:.4f}")
print(f"Test MSE: {knn_test_mse:.4f}")

print("\n========== MODEL 4: Decison Tree ==========")

dt_reg_pipeline = Pipeline([
    ("preprocessor", tree_preprocessor),
    ("model", DecisionTreeRegressor(random_state=RANDOM_STATE))
])

dt_reg_grid = {
    "model__max_depth": [None, 5, 10, 20, 30],
    "model__min_samples_leaf": [1, 2, 5, 10],
    "model__ccp_alpha": [0.0, 0.0001, 0.001, 0.01]
}

dt_reg_search = GridSearchCV(
    estimator=dt_reg_pipeline,
    param_grid=dt_reg_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=-1,
    verbose=1
)

dt_reg_search.fit(X_train_small, y_train_small)

best_dt_reg = dt_reg_search.best_estimator_
dt_cv_mse = -dt_reg_search.best_score_

dt_reg_train_mse = mean_squared_error(y_train_small, best_dt_reg.predict(X_train_small))

dt_reg_test_mse = mean_squared_error(y_test, best_dt_reg.predict(X_test))

print("\nDECISION TREE REGRESSION")
print("Best parameters:", dt_reg_search.best_params_)
print("Best CV MSE:", -dt_reg_search.best_score_)
print("Training MSE:", dt_reg_train_mse)
print("Test MSE:", dt_reg_test_mse)

print("\n========== MODEL 5: Bagged Decison Tree ==========")
base_tree_reg = DecisionTreeRegressor(random_state=RANDOM_STATE)

bag_reg_pipeline = Pipeline([
    ("preprocessor", tree_preprocessor),
    ("model", BaggingRegressor(
        estimator=base_tree_reg,
        random_state=RANDOM_STATE,
        n_jobs=1
    ))
])

bag_reg_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__estimator__max_depth": [None, 5, 10, 20],
    "model__estimator__min_samples_leaf": [1, 2, 5]
}

bag_reg_search = GridSearchCV(
    estimator=bag_reg_pipeline,
    param_grid=bag_reg_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=-1,
    verbose=1
)

bag_reg_search.fit(X_train_small, y_train_small)

best_bag_reg = bag_reg_search.best_estimator_
bag_cv_mse = -bag_reg_search.best_score_

bag_reg_train_mse = mean_squared_error(y_train_small, best_bag_reg.predict(X_train_small))

bag_reg_test_mse = mean_squared_error(y_test, best_bag_reg.predict(X_test))

print("\nBAGGED DECISION TREE")
print("Best parameters:", bag_reg_search.best_params_)
print("Best CV MSE:", -bag_reg_search.best_score_)
print("Training MSE:", bag_reg_train_mse)
print("Test MSE:", bag_reg_test_mse)

print("\n========== MODEL 6: Random Forest ==========")
rf_reg_pipeline = Pipeline([
    ("preprocessor", tree_preprocessor),
    ("model", RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=1
    ))
])

rf_reg_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_features": ["sqrt", 0.5, 1.0],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_leaf": [1, 2, 5]
}

rf_reg_search = GridSearchCV(
    estimator=rf_reg_pipeline,
    param_grid=rf_reg_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=-1,
    verbose=1
)

rf_reg_search.fit(X_train_small, y_train_small)

best_rf_reg = rf_reg_search.best_estimator_
rf_cv_mse = -rf_reg_search.best_score_

rf_reg_train_mse = mean_squared_error(y_train_small, best_rf_reg.predict(X_train_small))

rf_reg_test_mse = mean_squared_error(y_test, best_rf_reg.predict(X_test))

print("\nRANDOM FOREST REGRESSION")
print("Best parameters:", rf_reg_search.best_params_)
print("Best CV MSE:", -rf_reg_search.best_score_)
print("Training MSE:", rf_reg_train_mse)
print("Test MSE:", rf_reg_test_mse)

print("\n========== MODEL 7: Boosted Decision Tree ==========")
gb_reg_pipeline = Pipeline([
    ("preprocessor", tree_preprocessor),
    ("model", GradientBoostingRegressor(
        random_state=RANDOM_STATE
    ))
])

gb_reg_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.01, 0.05, 0.1],
    "model__max_depth": [2, 3, 5]
}

gb_reg_search = GridSearchCV(
    estimator=gb_reg_pipeline,
    param_grid=gb_reg_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=-1,
    verbose=1
)

gb_reg_search.fit(X_train_small, y_train_small)

best_gb_reg = gb_reg_search.best_estimator_
gb_cv_mse = -gb_reg_search.best_score_

gb_reg_train_pred = best_gb_reg.predict(X_train_small)
gb_reg_test_pred = best_gb_reg.predict(X_test)

gb_reg_train_mse = mean_squared_error(y_train_small, gb_reg_train_pred)
gb_reg_test_mse = mean_squared_error(y_test, gb_reg_test_pred)

print("\nGRADIENT BOOSTING REGRESSION")
print("Best parameters:", gb_reg_search.best_params_)
print("Best CV MSE:", -gb_reg_search.best_score_)
print("Training MSE:", gb_reg_train_mse)
print("Test MSE:", gb_reg_test_mse)

print("\n========== MODEL 8: Support Vector Machine ==========")
# --------------------------------------------------
# SVR pipeline
# --------------------------------------------------

svr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", SVR())
])

# Separate grids because gamma is relevant to RBF,
# but not to the linear kernel.
svr_grid = [
    {
        "model__kernel": ["linear"],
        "model__C": [0.1, 1, 10],
        "model__epsilon": [0.1, 0.5, 1.0]
    },
    {
        "model__kernel": ["rbf"],
        "model__C": [0.1, 1, 10],
        "model__gamma": ["scale", "auto", 0.01, 0.1],
        "model__epsilon": [0.1, 0.5, 1.0]
    }
]

svr_search = GridSearchCV(
    estimator=svr_pipeline,
    param_grid=svr_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=N_JOBS,
    verbose=1
)

svr_search.fit(X_train_small, y_train_small)

best_svr = svr_search.best_estimator_
svr_cv_mse = -svr_search.best_score_

svr_train_pred = best_svr.predict(X_train_small)
svr_test_pred = best_svr.predict(X_test)

svr_train_mse = mean_squared_error(y_train_small, svr_train_pred)

svr_test_mse = mean_squared_error(y_test, svr_test_pred)

print("\nSUPPORT VECTOR REGRESSION")
print("Best parameters:", svr_search.best_params_)
print("Best CV MSE:", -svr_search.best_score_)
print("Training Sample MSE:", svr_train_mse)
print("Test Sample MSE:", svr_test_mse)

# ============================================================
# 12. COMPARE REGRESSION MODELS
# ============================================================

regression_results = pd.DataFrame({
    "Model": [
        "Elastic Net + Feature Selection",
        "PCA + Linear Regression",
        "KNN Regression",
        "Decision Tree",
        "Bagged Decision Tree",
        "Random Forest",
        "Boosted Decision Tree",
        "SUPPORT VECTOR  Machince",
    ],

    "Best CV MSE": [
        elastic_cv_mse,
        pca_cv_mse,
        knn_cv_mse,
        dt_cv_mse,
        bag_cv_mse,
        rf_cv_mse,
        gb_cv_mse,
        svr_cv_mse,  
    ],

    "Training MSE": [
        elastic_train_mse,
        pca_train_mse,
        knn_train_mse,
        dt_reg_train_mse,
        bag_reg_train_mse,
        rf_reg_train_mse,
        gb_reg_train_mse,
        svr_train_mse,
    ],

    "Test MSE": [
        elastic_test_mse,
        pca_test_mse,
        knn_test_mse,
        dt_reg_test_mse,
        bag_reg_test_mse,
        rf_reg_test_mse,
        gb_reg_test_mse,
        svr_test_mse,
    ],
})

regression_results = regression_results.sort_values(
    "Best CV MSE"
).reset_index(drop=True)

print("\n========== REGRESSION MODEL COMPARISON ==========")

print(regression_results.to_string(index=False))

print("\nBest model based on cross-validation MSE:")
print(regression_results.iloc[0]["Model"])

print("\nRegression experiments complete!")
