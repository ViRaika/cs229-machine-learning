
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv('data.csv')

# 2. Extract features and target
X_raw = df[['x1', 'x2']].to_numpy(dtype=float)
Y = df['y'].to_numpy(dtype=float)

# 3. Standardize features
X_scaled = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)

# 4. Add dummy feature x0 = 1
X = np.c_[np.ones(X_scaled.shape[0]), X_scaled]

# 5. Initialize parameters
theta = np.zeros(X.shape[1])

alpha = 0.01
epochs = 1000

# 6. Widrow-Hoff / SGD
cost_history = []

for epoch in range(epochs):

    for i in range(X.shape[0]):
        prediction = X[i] @ theta
        error = Y[i] - prediction

        theta += alpha * error * X[i]

    # 7. Calculate cost after each epoch
    predictions = X @ theta
    cost = np.mean((predictions - Y)**2) / 2

    cost_history.append(cost)

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Cost = {cost:.6f}")

# 8. Final parameters
print("\nTheta values:", theta)

# 9. Plot convergence
plt.plot(cost_history)
plt.xlabel("Epoch")
plt.ylabel("Cost J(theta)")
plt.title("Widrow-Hoff Learning Convergence")
plt.grid()
plt.show()

# 10. Predictions
predictions = X @ theta

print("\nActual vs Predicted:")
for actual, predicted in zip(Y[:10], predictions[:10]):
    print(f"Actual: {actual:.3f}, Predicted: {predicted:.3f}")

theta_exact = np.linalg.pinv(X) @ Y

print("SGD theta:", theta)
print("Normal equation theta:", theta_exact)
