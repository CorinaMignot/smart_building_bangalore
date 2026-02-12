#%%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

# Load the dataset
data = pd.read_csv('building_data.csv')
# Display the first few rows of the dataset
# print(data.head())
data = data.dropna()

column_names = data.columns.tolist()

for col in column_names:
    if data[col].dtype == 'object':
        data[col] = pd.Categorical(data[col]).codes
input_features = data[['Area', 'Building_Type', 'Construction_Year', 'Number_of_Floors']]
target_variable = data['Occupancy_Rate']
input_features = input_features.values
target_variable = target_variable.values


# Split the data into training and testing sets


X_train, X_test, y_train, y_test = train_test_split(
    input_features, target_variable, test_size=0.2, random_state=42
)

x_scaler = StandardScaler()

X_train = x_scaler.fit_transform(X_train)
X_test = x_scaler.transform(X_test)


#%%
# Train the Kernel Ridge Regression model

model = KernelRidge(kernel='rbf', alpha=1.0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'Mean Squared Error: {mse}')
print(f'R^2 Score: {r2}')
plt.figure(figsize=(8, 8))
plt.rcParams.update({'font.size': 14})
plt.scatter(y_test, y_pred, alpha=0.6, edgecolors='k')
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel('True Values', fontsize=16)
plt.ylabel('Predicted Values', fontsize=16)
plt.title('True vs Predicted Occupancy Rate', fontsize=18)
plt.legend([f'R² = {r2:.4f}\nMSE = {mse:.4f}'], loc='upper left', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xlim(min_val, max_val)
plt.ylim(min_val, max_val)
plt.gca().set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.show()
# %%


rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

rf_mse = mean_squared_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)
print(f'Random Forest MSE: {rf_mse}')
print(f'Random Forest R^2: {rf_r2}')

plt.figure(figsize=(8, 8))
plt.rcParams.update({'font.size': 14})
plt.scatter(y_test, rf_pred, alpha=0.6, edgecolors='k')
min_val = min(y_test.min(), rf_pred.min())
max_val = max(y_test.max(), rf_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel('True Values', fontsize=16)
plt.ylabel('Predicted Values', fontsize=16)
plt.title('True vs Predicted Occupancy Rate (Random Forest)', fontsize=18)
plt.legend([f'R² = {rf_r2:.4f}\nMSE = {rf_mse:.4f}'], loc='upper left', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xlim(min_val, max_val)
plt.ylim(min_val, max_val)
plt.gca().set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.show()
#%%
svr_model = SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")
svr_model.fit(X_train, y_train)
svr_pred = svr_model.predict(X_test)

svr_mse = mean_squared_error(y_test, svr_pred)
svr_r2 = r2_score(y_test, svr_pred)
print(f'SVR MSE: {svr_mse}')
print(f'SVR R^2: {svr_r2}')

plt.figure(figsize=(8, 8))
plt.rcParams.update({'font.size': 14})
plt.scatter(y_test, svr_pred, alpha=0.6, edgecolors='k')
min_val = min(y_test.min(), svr_pred.min())
max_val = max(y_test.max(), svr_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel('True Values', fontsize=16)
plt.ylabel('Predicted Values', fontsize=16)
plt.title('True vs Predicted Occupancy Rate (SVR)', fontsize=18)
plt.legend([f'R² = {svr_r2:.4f}\nMSE = {svr_mse:.4f}'], loc='upper left', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xlim(min_val, max_val)
plt.ylim(min_val, max_val)
plt.gca().set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.show()
#%%
nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=1000,
    random_state=42
)
nn_model.fit(X_train, y_train)
nn_pred = nn_model.predict(X_test)

nn_mse = mean_squared_error(y_test, nn_pred)
nn_r2 = r2_score(y_test, nn_pred)
print(f'Neural Network MSE: {nn_mse}')
print(f'Neural Network R^2: {nn_r2}')

plt.figure(figsize=(8, 8))
plt.rcParams.update({'font.size': 14})
plt.scatter(y_test, nn_pred, alpha=0.6, edgecolors='k')
min_val = min(y_test.min(), nn_pred.min())
max_val = max(y_test.max(), nn_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel('True Values', fontsize=16)
plt.ylabel('Predicted Values', fontsize=16)
plt.title('True vs Predicted Occupancy Rate (Neural Network)', fontsize=18)
plt.legend([f'R² = {nn_r2:.4f}\nMSE = {nn_mse:.4f}'], loc='upper left', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xlim(min_val, max_val)
plt.ylim(min_val, max_val)
plt.gca().set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.show()
#%%
gpr_kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e1))
gpr_model = GaussianProcessRegressor(kernel=gpr_kernel, normalize_y=True, random_state=42)
gpr_model.fit(X_train, y_train)
gpr_pred, gpr_std = gpr_model.predict(X_test, return_std=True)

gpr_mse = mean_squared_error(y_test, gpr_pred)
gpr_r2 = r2_score(y_test, gpr_pred)
print(f'GPR MSE: {gpr_mse}')
print(f'GPR R^2: {gpr_r2}')

sorted_idx = np.argsort(y_test)
sorted_true = y_test[sorted_idx]
sorted_pred = gpr_pred[sorted_idx]
sorted_std = gpr_std[sorted_idx]

plt.figure(figsize=(10, 6))
plt.plot(sorted_true, sorted_pred, 'b.', alpha=0.6, label='Predicted')
plt.fill_between(
    sorted_true,
    sorted_pred - 1.96 * sorted_std,
    sorted_pred + 1.96 * sorted_std,
    color='blue',
    alpha=0.2,
    label='95% CI'
)
plt.plot(sorted_true, sorted_true, 'r--', lw=2, label='Ideal')
plt.xlabel('True Values', fontsize=14)
plt.ylabel('Predicted Values', fontsize=14)
plt.title('Gaussian Process Regression with Uncertainty', fontsize=16)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
#%%