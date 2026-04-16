# ==========================================================
# Energy-Aware RSSI Fingerprinting Indoor Localization
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

# ==========================================================
# 1. Anchor Node Positions (Sparse Deployment)
# ==========================================================

anchors = np.array([
    [0, 0],
    [10, 0],
    [0, 10],
    [10, 10]
])

AREA_SIZE = 10

# ==========================================================
# 2. RSSI Simulation Function (IMPROVED)
# ==========================================================

def simulate_rssi(x, y):
    rssi_values = []

    for ax, ay in anchors:
        distance = np.sqrt((x - ax)**2 + (y - ay)**2)

        # Log-distance path loss model
        rssi = -40 - 20 * np.log10(distance + 1)

        # Reduced noise for better accuracy
        noise = np.random.normal(0, 1)

        rssi_values.append(rssi + noise)

    return rssi_values

# ==========================================================
# 3. Dataset Generation
# ==========================================================

def generate_dataset():
    data = []

    for x in range(AREA_SIZE + 1):
        for y in range(AREA_SIZE + 1):
            rssi = simulate_rssi(x, y)
            data.append([x, y] + rssi)

    columns = ["x", "y", "A1", "A2", "A3", "A4"]
    return pd.DataFrame(data, columns=columns)

# ==========================================================
# 4. Feature Selection
# ==========================================================

def select_features(X):
    selector = VarianceThreshold(threshold=1)
    return selector.fit_transform(X)

# ==========================================================
# 5. Localization Error Function
# ==========================================================

def calculate_error(pred, true):
    error = np.sqrt(
        (pred[:, 0] - true[:, 0])**2 +
        (pred[:, 1] - true[:, 1])**2
    )
    return error.mean()

# ==========================================================
# 6. Energy-Aware Sampling
# ==========================================================

def adaptive_sampling(rssi_history):
    variance = np.var(rssi_history)

    if variance < 2:
        return 5
    else:
        return 1

# ==========================================================
# 7. Energy Consumption Model
# ==========================================================

def energy_consumption(samples):
    sensing_energy = 0.2
    transmission_energy = 0.5
    return samples * (sensing_energy + transmission_energy)

# ==========================================================
# 8. Train Models (IMPROVED KNN)
# ==========================================================

def train_models(X_train, y_train):
    knn = KNeighborsRegressor(n_neighbors=5)  # improved
    rf = RandomForestRegressor(n_estimators=100)

    knn.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    return knn, rf

# ==========================================================
# 9. Plot Results
# ==========================================================

def plot_results(true, pred, title):
    plt.figure()
    plt.scatter(true[:, 0], true[:, 1], label="True Location")
    plt.scatter(pred[:, 0], pred[:, 1], label="Predicted Location")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.show()

# ==========================================================
# 10. Main Execution
# ==========================================================

def main():

    print("Generating Dataset...")
    df = generate_dataset()

    # Features and Labels
    X = df[["A1", "A2", "A3", "A4"]]
    y = df[["x", "y"]]

    # Feature Selection
    X_selected = select_features(X)

    # Feature Scaling (VERY IMPORTANT)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Train Models
    knn, rf = train_models(X_train, y_train)

    # Predictions
    pred_knn = knn.predict(X_test)
    pred_rf = rf.predict(X_test)

    # Errors
    error_knn = calculate_error(pred_knn, y_test.values)
    error_rf = calculate_error(pred_rf, y_test.values)

    print("\nLocalization Error (KNN):", error_knn)
    print("Localization Error (Random Forest):", error_rf)

    # Energy-Aware Sampling Example
    sample_rssi = [-50, -51, -49.5, -50.2, -50.8]
    rate = adaptive_sampling(sample_rssi)

    samples_per_hour = int(3600 / rate)
    energy = energy_consumption(samples_per_hour)

    print("\nAdaptive Sampling Rate:", rate, "seconds")
    print("Estimated Energy Consumption:", energy)

    # Visualization
    plot_results(y_test.values, pred_knn, "KNN Localization")
    plot_results(y_test.values, pred_rf, "Random Forest Localization")

    print("\nProject Completed Successfully.")

# ==========================================================
# Run Program
# ==========================================================

if __name__ == "__main__":
    main()