import health
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


seed = 123
np.random.seed(seed)

df = health.load()["health_indicators"]

X = df[['bmi', 'menthlth', 'genhlth']]
y = df['physhlth']


x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=seed)


def create_matrix(x, max_degree):
    
    n_samples, n_features = x.shape
    
    # Number of columns:
    # 1 intercept + (number of features * number of degrees)
    n_columns = 1 + n_features * max_degree
    
    X_matrix = np.ones((n_samples, n_columns))
    
    column = 1
    
    for j in range(n_features):
        for degree in range(1, max_degree + 1):
            
            X_matrix[:, column] = x[:, j] ** degree
            
            column += 1
    
    return X_matrix



def fit_model(x_train, x_test, y_train, y_test, max_degree, feature_names):
    
    # Standardize training data
    ss = StandardScaler()
    
    x_train_scaled = ss.fit_transform(x_train)
    x_test_scaled = ss.transform(x_test)
    
    # create empty matrices
    X_train = create_matrix( x_train_scaled, max_degree)
    X_test = create_matrix(x_test_scaled, max_degree)

    
    results = []
    # Create coefficient names
    coefficient_names = ["Intercept"]

    for feature in feature_names:
        for degree in range(1, max_degree + 1):

            if degree == 1:
                coefficient_names.append(feature)
            else:
                coefficient_names.append(f"{feature}^{degree}")

    # Fit data
    for degree in range(1, max_degree + 1):
        
        n_features = x_train.shape[1]
        n_columns = 1 + n_features * degree
        
        lr = LinearRegression(fit_intercept=False)
        lr.fit(X_train[:, :n_columns], y_train)
        
        # Predictions
        y_pred_train = lr.predict( X_train[:, :n_columns])
        y_pred_test = lr.predict( X_test[:, :n_columns])
        
        # Metrics
        train_rmse = np.sqrt( mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)

        # Print model information
        print(f"\nDegree {degree}")
        print("-" * 40)

        print("Coefficients:")

        for name, coefficient in zip(
            coefficient_names[:n_columns],
            lr.coef_):
            print(f"  {name:15s} = {coefficient:.6f}")

        
        results.append({
            "degree": degree,
            "model": lr,
            "coefficients": lr.coef_.copy(),
            "coefficient_names": coefficient_names[:n_columns],
            "train_rmse": train_rmse,
            "test_rmse": test_rmse,
            "train_r2": train_r2,
            "test_r2": test_r2
        })
        
        print(
            f"Degree {degree}: "
            f"Train RMSE = {train_rmse:.3f}, "
            f"Test RMSE = {test_rmse:.3f}, "
            f"Train R² = {train_r2:.4f}, "
            f"Test R² = {test_r2:.4f}"
        )
    
    return ss, results


print("\n===================== MODEL 1 =====================")
print("BMI -> Physical Health")

scaler_1, results_1 = fit_model(x_train[['bmi']], x_test[['bmi']],
                                y_train, y_test, max_degree=2, feature_names=['bmi'])


# MODEL 1 PLOT

plt.figure(figsize=(9, 6))
x_plot_actual = np.linspace(x_train['bmi'].min(), x_train['bmi'].max(), 100)

# Convert actual BMI to standardized BMI
x_plot_scaled = scaler_1.transform(x_plot_actual.reshape(-1, 1))

# Plot each fitted model
colors = {1: "green", 2: "red"}
labels = {1: "Linear fit",2: "Quadratic fit"}

for result in results_1:
    
    degree = result["degree"]
    lr = result["model"]
    
    # Manually create plotting design matrix
    X_plot = create_matrix(x_plot_scaled, degree)
    
    y_plot = lr.predict(X_plot)
    
    plt.plot(x_plot_actual, y_plot, color=colors[degree], label=labels[degree])

plt.scatter(x_train['bmi'], y_train, color = 'gray', alpha=0.1,)
plt.xlabel("BMI")
plt.ylabel("Poor Physical Health Days")
plt.title("BMI vs. Poor Physical Health Days")
plt.legend()
plt.show()


print("\n===================== MODEL 2 =====================")
print("BMI + Mental Health -> Physical Health")

scaler_2, results_2 = fit_model(x_train[['bmi', 'menthlth']], x_test[['bmi', 'menthlth']],
                                y_train, y_test, max_degree=1, feature_names=['bmi', 'menthlth'])


print("\n===================== MODEL 3 =====================")
print("BMI + Mental Health + General Health -> Physical Health")

scaler_3, results_3 = fit_model(x_train[['bmi', 'menthlth', 'genhlth']], x_test[['bmi', 'menthlth', 'genhlth']],
                                y_train, y_test, max_degree=1, feature_names=['bmi', 'menthlth', 'genhlth'])


print("\n===================== SUMMARY =====================")

for model_name, results in [("Model 1", results_1), ("Model 2", results_2),
                             ("Model 3", results_3)]:
    
    for result in results:
        
        print(
            f"{model_name}, "
            f"Degree {result['degree']}: "
            f"Test RMSE = {result['test_rmse']:.3f}, "
            f"Test R² = {result['test_r2']:.4f}, "
            f"Train RMSE = {result['train_rmse']:.3f}, "
            f"Train R² = {result['train_r2']:.4f}"
        )

