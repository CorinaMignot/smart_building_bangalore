#%%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the dataset
data = pd.read_csv('building_data.csv')
# Display the first few rows of the dataset
# print(data.head())
data = data.dropna()

column_names = data.columns.tolist()
print(column_names)

for col in column_names:
    if data[col].dtype == 'object':
        data[col] = pd.Categorical(data[col]).codes

for col in column_names:
    if data[col].dtype in ['int64', 'float64']:
        plt.figure(figsize=(10, 6))
        plt.hist(data[col], bins=30, edgecolor='k')
        plt.title(f'Histogram of {col}')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.grid()
        plt.show()


# Compute Pearson correlation matrix
correlation_matrix = data.corr(method='spearman')

# Visualize the correlation matrix
plt.figure(figsize=(12, 10))
plt.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(label='Correlation Coefficient')
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45, ha='right')
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.title('Spearman Correlation Matrix')
plt.tight_layout()
plt.show()



# Visualize the correlation matrix
correlation_matrix = data.corr(method='pearson')

plt.figure(figsize=(12, 10))
plt.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(label='Correlation Coefficient')
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45, ha='right')
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.title('Pearson Correlation Matrix')
plt.tight_layout()
plt.show()
# %%
