import health
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


seed = 123
np.random.seed(seed)

df = health.load()["health_indicators"]

categorical_cols = [
    "highbp",
    "highchol",
    "cholcheck",
    "smoker",
    "stroke",
    "heartdiseaseorattack",
    "hvyalcoholconsump",
    "anyhealthcare",
    "nodocbccost",
    "genhlth",
    "diffwalk",
    "sex",
    "education",
    "diabetes_012"
]

numeric_cols = [
    "bmi",
    "physactivity",
    "fruits",
    "veggies",
    "menthlth",
    "physhlth",
    "age",
    "income",
]

# Define target and feature sets for different types of models
df = df.dropna(subset=["highbp"]) # drop rows where target is missing
y_num = df['physhlth']
y_cat = df["highbp"]
X_knn = df[["bmi", "age"]]
X = df[numeric_cols + categorical_cols].drop(columns=["highbp"]) # or physhlth



# ----------------------------------------------------------
# 2. Create training and test sets
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(X_knn, y_cat, test_size=0.20, random_state=123, 
                                                    stratify=y_cat)


# Define the values of k
k_values = [1, 20, 200]
#k_values = [1, 7, 25]


# Set colors
# Background colors for the predicted decision regions
background_cmap = ListedColormap([
    "#B7D7F0",  # light blue: predicted no high blood pressure
    "#F4B6B6"   # light red: predicted high blood pressure
])

# Stronger colors for the actual observations
point_colors = {
    0: "#0066CC",  # blue: actual no high blood pressure
    1: "#CC0000"   # red: actual high blood pressure
}


# Set common axis limits
x_padding = 0.05 * (X_train["bmi"].max() - X_train["bmi"].min())
y_padding = 0.05 * (X_train["age"].max() - X_train["age"].min())

x_limits = (
    X_train["bmi"].min() - x_padding,
    X_train["bmi"].max() + x_padding
    )

y_limits = (
    X_train["age"].min() - y_padding,
    X_train["age"].max() + y_padding
    )


# Create one figure with three panels
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 6), sharex=True, sharey=True)

# Fit and plot each KNN model
for ax, k in zip(axes, k_values):
    knn_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))])

    # Fit the pipeline
    knn_pipeline.fit(X_train, y_train)

    # Display predicted decision regions
    DecisionBoundaryDisplay.from_estimator(knn_pipeline,
        X_train, response_method="predict", plot_method="pcolormesh", cmap=background_cmap, 
        alpha=0.55, ax=ax, grid_resolution=200, xlabel="BMI", ylabel="Age")

    # Overlay actual test observations
    for response_value in [0, 1]:
        category = y_test == response_value

        ax.scatter( X_test.loc[category, "bmi"], X_test.loc[category, "age"],
            color=point_colors[response_value], edgecolor="white", linewidth=0.4, s=28,
            alpha=0.75, label=( "No high blood pressure" if response_value == 0 else "High blood pressure"))

    # Use identical limits for every panel
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)

    # Labels and title
    ax.set_title(f"KNN Decision Regions: k = {k}", fontsize=14)
    ax.set_xlabel("Body Mass Index, BMI", fontsize=11)
    ax.set_ylabel("Age in years", fontsize=11)

    ax.legend(loc="upper right", fontsize=9)


# Add an overall title and format the figure
fig.suptitle("KNN Classification of High Blood Pressure Using BMI and Age", fontsize=16)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()