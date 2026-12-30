import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import health

df = health.load()["health_indicators"]

# ----------------------------------------------------------
# 1. Define the target and predictors
# ----------------------------------------------------------
categorical_cols = [
    "diabetes_012",
    "highchol",
    "cholcheck",
    "smoker",
    "stroke",
    "heartdiseaseorattack",
    "hvyalcoholconsump",
    "anyhealthcare",
    "nodocbccost",
    "diffwalk",
    "sex",
]

numeric_cols = [
    "bmi",
    "physactivity",
    "fruits",
    "veggies",
    "menthlth",
    "physhlth",
    "age",
]

ordinal_cols = [
    "genhlth", # already ordinal encoded
    "education", # already ordinal encoded
    "income",
]

target_col = "highbp"

predictor_cols = numeric_cols + categorical_cols + ordinal_cols


# ----------------------------------------------------------
# 2. Create X and y
# ----------------------------------------------------------

# Remove observations only when the target is missing.
# Predictor missing values will be handled by the pipeline.
model_df = df[predictor_cols + [target_col]].copy()
model_df = model_df.dropna(subset=[target_col])

X = model_df[predictor_cols]
y = model_df[target_col].astype(int)

print(f"Number of observations: {len(model_df):,}")
print(f"Number of predictors: {len(predictor_cols)}")


# ----------------------------------------------------------
# 3. Print the response distribution and baseline accuracy
# ----------------------------------------------------------

class_counts = y.value_counts().sort_index()
class_proportions = y.value_counts(normalize=True).sort_index()

print("\nResponse counts:")
print(class_counts)

print("\nResponse proportions:")
print(class_proportions)

majority_class = y.value_counts().idxmax()
majority_baseline = y.value_counts(normalize=True).max()

print(f"\nMost common response category: {majority_class}")
print(
    f"Majority-class baseline accuracy: "
    f"{majority_baseline:.4f} "
    f"({majority_baseline:.2%})"
)


# ----------------------------------------------------------
# 4. Create preprocessing pipelines
# ----------------------------------------------------------

# Numeric predictors:
# 1. Replace missing values with the training-fold median.
# 2. Standardize predictors because KNN uses distances.
numeric_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# Categorical predictors:
# 1. Replace missing values with the most frequent category.
# 2. One-hot encode the categories.
categorical_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_preprocessor, numeric_cols),
        ("categorical", categorical_preprocessor, categorical_cols),
    ]
)


# ----------------------------------------------------------
# 5. Build the complete KNN pipeline
# ----------------------------------------------------------

knn_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("knn", KNeighborsClassifier()),
    ]
)


# ----------------------------------------------------------
# 6. Set up 5-fold stratified cross-validation
# ----------------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=123
)


# ----------------------------------------------------------
# 7. Create a valid range of k values
# ----------------------------------------------------------

# Each validation fold uses approximately 20% of the data.
# Therefore, the smallest training fold contains approximately
# 80% of the observations.
smallest_training_fold = (
    len(X) - int(np.ceil(len(X) / cv.get_n_splits()))
)

maximum_k = min(50, smallest_training_fold)

if maximum_k < 1:
    raise ValueError(
        "There are not enough observations to run 5-fold "
        "cross-validation."
    )

# Search every integer from 1 through 50, unless the training
# folds contain fewer than 50 observations.
#k_values = list(range(1, maximum_k + 1))
k_values = list(range(1, maximum_k + 1, 2))

print(f"\nSearching k values from 1 through {maximum_k}.")
print(
    "Approximate number of observations in the smallest "
    f"training fold: {smallest_training_fold:,}"
)


# ----------------------------------------------------------
# 8. Run GridSearchCV
# ----------------------------------------------------------

param_grid = {
    "knn__n_neighbors": k_values
}

grid_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    return_train_score=True,
    verbose=2, # to see seach progress
)

grid_search.fit(X, y)


# ----------------------------------------------------------
# 9. Print the best cross-validation result
# ----------------------------------------------------------

best_k = grid_search.best_params_["knn__n_neighbors"]
best_cv_accuracy = grid_search.best_score_

print("\n======== GRID SEARCH RESULTS ========")
print(f"Best k: {best_k}")
print(
    f"Best mean cross-validation accuracy: "
    f"{best_cv_accuracy:.4f} "
    f"({best_cv_accuracy:.2%})"
)

improvement = best_cv_accuracy - majority_baseline

print(
    f"Accuracy improvement over majority baseline: "
    f"{improvement:.4f} "
    f"({improvement * 100:.2f} percentage points)"
)


# ----------------------------------------------------------
# 10. Store the cross-validation results
# ----------------------------------------------------------

cv_results = pd.DataFrame(grid_search.cv_results_)

results_df = pd.DataFrame(
    {
        "k": cv_results["param_knn__n_neighbors"].astype(int),
        "mean_cv_accuracy": cv_results["mean_test_score"],
        "std_cv_accuracy": cv_results["std_test_score"],
        "mean_training_accuracy": cv_results["mean_train_score"],
    }
).sort_values("k")

print("\nTop 10 values of k:")
print(
    results_df
    .sort_values("mean_cv_accuracy", ascending=False)
    .head(10)
    .to_string(index=False)
)


# ----------------------------------------------------------
# 11. Graph k versus mean cross-validation accuracy
# ----------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["k"],
    results_df["mean_cv_accuracy"],
    marker="o",
    markersize=4,
    linewidth=1.5,
    label="Mean 5-fold CV accuracy",
)

# Add a horizontal majority-class reference line
plt.axhline(
    majority_baseline,
    linestyle="--",
    linewidth=1.5,
    label=f"Majority baseline = {majority_baseline:.3f}",
)

# Identify the best k
plt.scatter(
    best_k,
    best_cv_accuracy,
    s=100,
    zorder=3,
    label=f"Best k = {best_k}",
)

plt.xlabel("Number of neighbors, k")
plt.ylabel("Mean cross-validation accuracy")
plt.title("KNN: Mean 5-Fold Cross-Validation Accuracy by k")
plt.xticks(range(1, maximum_k + 1, 2))
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# 12. Access the final fitted model
# ----------------------------------------------------------

# GridSearchCV automatically refits the pipeline using the
# best k and all available observations.
best_knn_model = grid_search.best_estimator_

print("\nBest fitted pipeline:")
print(best_knn_model)