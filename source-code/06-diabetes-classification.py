
"""
DIABETES CLASSIFICATION MODEL COMPARISON

Models:
    1. Elastic-Net Logistic Regression + SelectKBest
    2. PCA + Logistic Regression
    3. K-Nearest Neighbors Classification

Target:
    0 = No diabetes (including prediabetes)
    1 = Diabetes

Class imbalance:
    Logistic Regression:
        class_weight="balanced"

    KNN:
        RandomUnderSampler inside CV pipeline

Evaluation:
    - 5-fold stratified cross-validation
    - Macro-F1 for hyperparameter selection
    - Training accuracy
    - Test accuracy
    - Training macro-F1
    - Test macro-F1

"""

import health
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score, classification_report, confusion_matrix
)

from imblearn.under_sampling import RandomUnderSampler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


# ============================================================
# 1. SETTINGS
# ============================================================

RANDOM_STATE = 491
TEST_SIZE = 0.20
N_JOBS = -1


# ============================================================
# 2. LOAD DATA
# ============================================================

df = health.load()["health_indicators"].copy()

df.columns = df.columns.str.lower()

print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False))

print("\nTotal missing values:", df.isnull().sum().sum())

print("\nDuplicate rows:", df.duplicated().sum())


# ============================================================
# 3. CREATE BINARY TARGET
# ============================================================

TARGET_SOURCE = "diabetes_012"
TARGET = "diabetes"

print("\n========== ORIGINAL DIABETES DISTRIBUTION ==========")

print(
    df[TARGET_SOURCE]
    .value_counts(dropna=False)
    .sort_index()
)

# Original:
# 0 = No diabetes
# 1 = Prediabetes
# 2 = Diabetes

# New binary response:
# 0 = No diabetes / prediabetes
# 1 = Diabetes

df[TARGET] = df[TARGET_SOURCE].map({
    0: 0,
    1: 0,
    2: 1,
})

# Remove original target to prevent leakage.
df = df.drop(columns=[TARGET_SOURCE])


# ============================================================
# 4. DEFINE PREDICTORS
# ============================================================

numeric_features = [
    "age",
    "bmi",
    "income",
    "physactivity",
    "fruits",
    "veggies",
    "menthlth",
    "physhlth",
]

ordinal_features = [
    "education",
    "genhlth",
]

binary_features = [
    "sex",
    "highbp",
    "highchol",
    "cholcheck",
    "smoker",
    "stroke",
    "heartdiseaseorattack",
    "hvyalcoholconsump",
    "anyhealthcare",
    "nodocbccost",
    "diffwalk",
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
# 5. TARGET VALIDATION
# ============================================================

df = df.dropna(subset=[TARGET]).copy()

df[TARGET] = df[TARGET].astype(int)

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Unexpected diabetes target values.")

print("\n========== TARGET VALIDATION ==========")

print("Observations:", len(df))
print("Missing target values:", df[TARGET].isna().sum())


# ============================================================
# 6. CONVERT BINARY CATEGORICAL VARIABLES
# ============================================================

for col in binary_features:

    df[col] = df[col].replace({
        0: "No",
        1: "Yes",
    })


# ============================================================
# 7. CHECK CLASS IMBALANCE
# ============================================================

print("\n========== CLASS IMBALANCE ==========")

class_counts = df[TARGET].value_counts().sort_index()

class_percentages = (
    df[TARGET].value_counts(normalize=True).sort_index() * 100
)

class_summary = pd.DataFrame({
    "Count": class_counts,
    "Percentage": class_percentages,
})

class_summary.index = [
    "No diabetes (0)" if i == 0 else "Diabetes (1)"
    for i in class_summary.index
]

print(class_summary)

print(
    "\nMajority/minority ratio:",
    round(class_counts.max() / class_counts.min(), 2),
    ": 1",
)

if class_percentages.min() < 20:
    print(
        "\nWARNING: Significant class imbalance detected."
    )


# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_train_small, _, y_train_small, _ = train_test_split(
    X_train,
    y_train,
    train_size=25000,
    stratify=y_train,
    random_state=RANDOM_STATE
)
print("\n========== TRAIN / TEST SPLIT ==========")

print("Training observations:", len(X_train))
print("Test observations:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTest class distribution:")
print(y_test.value_counts(normalize=True) * 100)


# ============================================================
# 9. PREPROCESSING
# ============================================================

numeric_transformer = SklearnPipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

ordinal_transformer = SklearnPipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

binary_transformer = SklearnPipeline(steps=[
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


# ============================================================
# 10. CROSS-VALIDATION SETTINGS
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

SCORING = "f1_macro"


# ============================================================
# 11. MODEL 1: ELASTIC-NET LOGISTIC REGRESSION
# ============================================================

# class_weight="balanced" adjusts the loss contribution
# of each class using its frequency in the current fold.

logistic_pipeline = SklearnPipeline(steps=[
    ("preprocessor", preprocessor),

    ("feature_selection", SelectKBest(
        score_func=f_classif,
    )),

    ("model", LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        class_weight="balanced",
        max_iter=5000,
        random_state=RANDOM_STATE,
    )),
])

logistic_grid = {
    "feature_selection__k": [5, 10, 15, "all"],

    "model__C": [0.01, 0.1, 1, 10],

    "model__l1_ratio": [0.0, 0.5, 1.0],
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring=SCORING,
    cv=cv,
    n_jobs=N_JOBS,
    refit=True,
    verbose=1,
)

print("\n========== MODEL 1: ELASTIC-NET LOGISTIC REGRESSION ==========")

logistic_search.fit(X_train_small, y_train_small)

best_logistic = logistic_search.best_estimator_

logistic_train_pred = best_logistic.predict(X_train_small)
logistic_test_pred = best_logistic.predict(X_test)

logistic_train_accuracy = accuracy_score(
    y_train_small,
    logistic_train_pred,
)

logistic_test_accuracy = accuracy_score(
    y_test,
    logistic_test_pred,
)

logistic_train_f1 = f1_score(
    y_train_small,
    logistic_train_pred,
    average="macro",
)

logistic_test_f1 = f1_score(
    y_test,
    logistic_test_pred,
    average="macro",
)

logistic_cv_f1 = logistic_search.best_score_

print("\nBest hyperparameters:")
print(logistic_search.best_params_)

print(f"Mean CV Macro-F1: {logistic_cv_f1:.4f}")

print(f"Training Accuracy: {logistic_train_accuracy:.4f}")
print(f"Test Accuracy: {logistic_test_accuracy:.4f}")

print(f"Training Macro-F1: {logistic_train_f1:.4f}")
print(f"Test Macro-F1: {logistic_test_f1:.4f}")


# ============================================================
# 12. MODEL 2: PCA + LOGISTIC REGRESSION
# ============================================================

# PCA is fitted before the logistic model.
# Class weighting addresses imbalance without resampling.

pca_logistic_pipeline = SklearnPipeline(steps=[
    ("preprocessor", preprocessor),

    ("pca", PCA(
        svd_solver="full",
    )),

    ("model", LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=3000,
        random_state=RANDOM_STATE,
    )),
])

pca_logistic_grid = {
    "pca__n_components": [0.80, 0.90, 0.95, 0.99],

    "model__C": [0.01, 0.1, 1, 10],
}

pca_logistic_search = GridSearchCV(
    estimator=pca_logistic_pipeline,
    param_grid=pca_logistic_grid,
    scoring=SCORING,
    cv=cv,
    n_jobs=N_JOBS,
    refit=True,
    verbose=1,
)

print("\n========== MODEL 2: PCA + LOGISTIC REGRESSION ==========")

pca_logistic_search.fit(X_train_small, y_train_small)

best_pca_logistic = pca_logistic_search.best_estimator_

pca_logistic_train_pred = best_pca_logistic.predict(X_train_small)
pca_logistic_test_pred = best_pca_logistic.predict(X_test)

pca_logistic_train_accuracy = accuracy_score(
    y_train_small,
    pca_logistic_train_pred,
)

pca_logistic_test_accuracy = accuracy_score(
    y_test,
    pca_logistic_test_pred,
)

pca_logistic_train_f1 = f1_score(
    y_train_small,
    pca_logistic_train_pred,
    average="macro",
)

pca_logistic_test_f1 = f1_score(
    y_test,
    pca_logistic_test_pred,
    average="macro",
)

pca_logistic_cv_f1 = pca_logistic_search.best_score_

print("\nBest hyperparameters:")
print(pca_logistic_search.best_params_)

print(f"Mean CV Macro-F1: {pca_logistic_cv_f1:.4f}")

print(f"Training Accuracy: {pca_logistic_train_accuracy:.4f}")
print(f"Test Accuracy: {pca_logistic_test_accuracy:.4f}")

print(f"Training Macro-F1: {pca_logistic_train_f1:.4f}")
print(f"Test Macro-F1: {pca_logistic_test_f1:.4f}")


# ============================================================
# 13. MODEL 3: K-NEAREST NEIGHBORS CLASSIFICATION
# ============================================================

# KNN has no built-in class_weight parameter.
# RandomUnderSampler balances each training fold.
#
# Validation folds and the final test set are never resampled.

knn_pipeline = ImbPipeline(steps=[
    ("preprocessor", preprocessor),

    ("sampler", RandomUnderSampler(
        random_state=RANDOM_STATE,
    )),

    ("model", KNeighborsClassifier(
        weights="uniform",
        n_jobs=-1,
    )),
])

knn_grid = {
    "model__n_neighbors": [5, 11, 21, 31, 51],
}

knn_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=knn_grid,
    scoring=SCORING,
    cv=cv,
    n_jobs=1,
    refit=True,
    verbose=1,
)

print("\n========== MODEL 3: KNN CLASSIFICATION ==========")

knn_search.fit(X_train_small, y_train_small)

best_knn = knn_search.best_estimator_

knn_train_pred = best_knn.predict(X_train_small)
knn_test_pred = best_knn.predict(X_test)

knn_train_accuracy = accuracy_score(y_train_small, knn_train_pred,)
knn_test_accuracy = accuracy_score(y_test, knn_test_pred,)
knn_train_f1 = f1_score(y_train_small, knn_train_pred, average="macro",)
knn_test_f1 = f1_score(y_test, knn_test_pred, average="macro",)
knn_cv_f1 = knn_search.best_score_

print("\nBest hyperparameters:")
print(knn_search.best_params_)

print(f"Mean CV Macro-F1: {knn_cv_f1:.4f}")

print(f"Training Accuracy: {knn_train_accuracy:.4f}")
print(f"Test Accuracy: {knn_test_accuracy:.4f}")

print(f"Training Macro-F1: {knn_train_f1:.4f}")
print(f"Test Macro-F1: {knn_test_f1:.4f}")

print("\n========== MODEL 4: Decison Tree ==========")

dt_clf_pipeline = SklearnPipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ))
])

dt_clf_grid = {
    "model__max_depth": [None, 5, 10, 20],
    "model__min_samples_leaf": [1, 5],
    "model__ccp_alpha": [0.001, 0.01]
}


dt_clf_search = GridSearchCV(
    estimator=dt_clf_pipeline,
    param_grid=dt_clf_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=N_JOBS,
    verbose=1
)

dt_clf_search.fit(X_train_small, y_train_small)

best_dt_clf = dt_clf_search.best_estimator_

dt_clf_train_pred = best_dt_clf.predict(X_train_small)
dt_clf_test_pred = best_dt_clf.predict(X_test)

dt_train_accuracy = accuracy_score(y_train_small, dt_clf_train_pred,)
dt_test_accuracy = accuracy_score(y_test, dt_clf_test_pred,)
dt_train_f1 = f1_score(y_train_small, dt_clf_train_pred, average="macro",)
dt_test_f1 = f1_score(y_test, dt_clf_test_pred, average="macro",)
dt_cv_f1 = dt_clf_search.best_score_

print("\nDECISION TREE CLASSIFICATION")
print("Best parameters:", dt_clf_search.best_params_)
print("Best CV Macro-F1:", dt_clf_search.best_score_)

print("Training Accuracy:",
      accuracy_score(y_train_small, dt_clf_train_pred))
print("Training Macro-F1:", dt_train_f1)
print("Test Accuracy:",dt_test_accuracy)
print("Test Macro-F1:", dt_test_f1)

print("\nTest Classification Report:")
print(classification_report(y_test, dt_clf_test_pred))

print("Test Confusion Matrix:")
print(confusion_matrix(y_test, dt_clf_test_pred))


print("\n========== MODEL 5: Bagged Decison Tree ==========")

base_tree_clf = DecisionTreeClassifier(
    class_weight="balanced",
    random_state=RANDOM_STATE
)

bag_clf_pipeline = SklearnPipeline([
    ("preprocessor", preprocessor),
    ("model", BaggingClassifier(
        estimator=base_tree_clf,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    ))
])

bag_clf_grid = {
    "model__n_estimators": [100, 300],
    "model__estimator__max_depth": [5, 10, 20, 30],
    "model__estimator__min_samples_leaf": [1, 2, 5]
}

bag_clf_search = GridSearchCV(
    estimator=bag_clf_pipeline,
    param_grid=bag_clf_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=N_JOBS,
    verbose=1
)

bag_clf_search.fit(X_train_small, y_train_small)

best_bag_clf = bag_clf_search.best_estimator_

bag_clf_train_pred = best_bag_clf.predict(X_train_small)
bag_clf_test_pred = best_bag_clf.predict(X_test)

bag_train_accuracy = accuracy_score(y_train_small, bag_clf_train_pred,)
bag_test_accuracy = accuracy_score(y_test, bag_clf_test_pred,)
bag_train_f1 = f1_score(y_train_small, bag_clf_train_pred, average="macro",)
bag_test_f1 = f1_score(y_test, bag_clf_test_pred, average="macro",)
bag_cv_f1 = bag_clf_search.best_score_

print("\nBAGGED DECISION TREE CLASSIFICATION")
print("Best parameters:", bag_clf_search.best_params_)
print("Best CV Macro-F1:", bag_clf_search.best_score_)

print("Training Accuracy:", bag_train_accuracy)
print("Training Macro-F1:", bag_train_f1)

print("Test Accuracy:", bag_test_accuracy)
print("Test Macro-F1:", bag_test_f1)

print("\nTest Classification Report:")
print(classification_report(y_test, bag_clf_test_pred))

print("Test Confusion Matrix:")
print(confusion_matrix(y_test, bag_clf_test_pred))

print("\n========== MODEL 6: Random Forest ==========")

rf_clf_pipeline = SklearnPipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    ))
])

rf_clf_grid = {
    "model__n_estimators": [100, 200],
    "model__max_features": ["sqrt", 0.5, 1.0],
    "model__max_depth": [10, 20],
    "model__min_samples_leaf": [1, 5]
}

rf_clf_search = GridSearchCV(
    estimator=rf_clf_pipeline,
    param_grid=rf_clf_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=N_JOBS,
    verbose=1
)

rf_clf_search.fit(X_train_small, y_train_small)

best_rf_clf = rf_clf_search.best_estimator_

rf_clf_train_pred = best_rf_clf.predict(X_train_small)
rf_clf_test_pred = best_rf_clf.predict(X_test)

rf_train_accuracy = accuracy_score(y_train_small, rf_clf_train_pred,)
rf_test_accuracy = accuracy_score(y_test, rf_clf_test_pred,)
rf_train_f1 = f1_score(y_train_small, rf_clf_train_pred, average="macro",)
rf_test_f1 = f1_score(y_test, rf_clf_test_pred, average="macro",)
rf_cv_f1 = rf_clf_search.best_score_


print("\nRANDOM FOREST CLASSIFICATION")
print("Best parameters:", rf_clf_search.best_params_)
print("Best CV Macro-F1:", rf_clf_search.best_score_)

print("Training Accuracy:", rf_train_accuracy)
print("Training Macro-F1:", rf_train_f1)

print("Test Accuracy:", rf_test_accuracy)
print("Test Macro-F1:", rf_test_f1)

print("\nTest Classification Report:")
print(classification_report(y_test, rf_clf_test_pred))

print("Test Confusion Matrix:")
print(confusion_matrix(y_test, rf_clf_test_pred))

print("\n========== MODEL 7: Boosted Decison Tree ==========")

gb_clf_pipeline = SklearnPipeline([
    ("preprocessor", preprocessor),
    ("model", GradientBoostingClassifier(
        random_state=RANDOM_STATE
    ))
])

gb_clf_grid = {
    "model__n_estimators": [100, 200],
    "model__learning_rate": [0.01, 0.1],
    "model__max_depth": [2, 3, 5]
}

gb_clf_search = GridSearchCV(
    estimator=gb_clf_pipeline,
    param_grid=gb_clf_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=N_JOBS,
    verbose=1
)

# Calculate balanced class weights for the training observations
gb_class_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train_small
)

gb_clf_search.fit(X_train_small, y_train_small, model__sample_weight=gb_class_weights)

best_gb_clf = gb_clf_search.best_estimator_

gb_clf_train_pred = best_gb_clf.predict(X_train_small)
gb_clf_test_pred = best_gb_clf.predict(X_test)

gb_clf_train_accuracy = accuracy_score(
    y_train_small, gb_clf_train_pred
)
gb_clf_test_accuracy = accuracy_score(
    y_test, gb_clf_test_pred
)

gb_clf_train_f1 = f1_score(
    y_train_small, gb_clf_train_pred, average="macro"
)
gb_clf_test_f1 = f1_score(
    y_test, gb_clf_test_pred, average="macro"
)

print("\nGRADIENT BOOSTING CLASSIFICATION")
print("Best parameters:", gb_clf_search.best_params_)
print("Best CV Macro-F1:", gb_clf_search.best_score_)
print("Training Accuracy:", gb_clf_train_accuracy)
print("Training Macro-F1:", gb_clf_train_f1)
print("Test Accuracy:", gb_clf_test_accuracy)
print("Test Macro-F1:", gb_clf_test_f1)

print("\nTest Classification Report:")
print(classification_report(y_test, gb_clf_test_pred))

print("Test Confusion Matrix:")
print(confusion_matrix(y_test, gb_clf_test_pred))

print("\n========== MODEL 8: Support Vector Machine ==========")

svc_pipeline = SklearnPipeline([
    ("preprocessor", preprocessor),
    ("model", SVC(
        class_weight="balanced"
    ))
])

svc_grid = [
    {
        "model__kernel": ["linear"],
        "model__C": [0.1, 1, 10]
    },
    {
        "model__kernel": ["rbf"],
        "model__C": [0.1, 1, 10],
        "model__gamma": ["scale", "auto", 0.01, 0.1]
    }
]

svc_search = GridSearchCV(
    estimator=svc_pipeline,
    param_grid=svc_grid,
    scoring=SCORING,
    cv=cv,
    refit=True,
    n_jobs=-1,
    verbose=1
)

svc_search.fit(X_train_small, y_train_small)

best_svc = svc_search.best_estimator_

svc_train_pred = best_svc.predict(X_train_small)
svc_test_pred = best_svc.predict(X_test)

svc_train_accuracy = accuracy_score(
    y_train_small, svc_train_pred
)

svc_test_accuracy = accuracy_score(
    y_test, svc_test_pred
)

svc_train_f1 = f1_score(
    y_train_small, svc_train_pred, average="macro"
)

svc_test_f1 = f1_score(
    y_test, svc_test_pred, average="macro"
)

print("\nSUPPORT VECTOR CLASSIFICATION")
print("Best parameters:", svc_search.best_params_)
print("Best CV Macro-F1:", svc_search.best_score_)
print("Training Sample Accuracy:", svc_train_accuracy)
print("Training Sample Macro-F1:", svc_train_f1)
print("Test Sample Accuracy:", svc_test_accuracy)
print("Test Sample Macro-F1:", svc_test_f1)

print("\nTest Sample Classification Report:")
print(classification_report(y_test, svc_test_pred))

print("Test Sample Confusion Matrix:")
print(confusion_matrix(y_test, svc_test_pred))

# ============================================================
# 14. COMPARE CLASSIFICATION MODELS
# ============================================================

classification_results = pd.DataFrame({
    "Model": [
        "Elastic-Net Logistic Regression",
        "PCA + Logistic Regression",
        "KNN Classification",
        "Decision Tree",
        "Bagged Decision Tree",
        "Random Forest",
        "Boosted Decision Tree",
        "SUPPORT VECTOR  Machince",
    ],

    "Best CV Macro-F1": [
        logistic_cv_f1,
        pca_logistic_cv_f1,
        knn_cv_f1,
        dt_cv_f1,
        bag_cv_f1,
        rf_cv_f1,
        best_gb_clf,
        best_svc,

    ],

    "Training Accuracy": [
        logistic_train_accuracy,
        pca_logistic_train_accuracy,
        knn_train_accuracy,
        dt_train_accuracy,
        bag_train_accuracy,
        rf_train_accuracy,
        gb_clf_train_accuracy,
        svc_train_accuracy,
    ],

    "Test Accuracy": [
        logistic_test_accuracy,
        pca_logistic_test_accuracy,
        knn_test_accuracy,
        dt_test_accuracy,
        bag_test_accuracy,
        rf_test_accuracy,
        gb_clf_test_accuracy,
        svc_test_accuracy,
    ],

    "Training Macro-F1": [
        logistic_train_f1,
        pca_logistic_train_f1,
        knn_train_f1,
        dt_train_f1,
        bag_train_f1,
        rf_train_f1,
        gb_clf_train_f1,
        svc_train_f1,
    ],

    "Test Macro-F1": [
        logistic_test_f1,
        pca_logistic_test_f1,
        knn_test_f1,
        dt_test_f1,
        bag_test_f1,
        rf_test_f1,
        gb_clf_test_f1,
        svc_test_f1,
    ],
})


print("\n========== CLASSIFICATION MODEL COMPARISON ==========")

print(classification_results.to_string(index=False))

print("\nBest model based on cross-validation Macro-F1:")
print(classification_results.iloc[0]["Model"])

print("\nClassification experiments complete!")
