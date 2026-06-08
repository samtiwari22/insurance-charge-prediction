import numpy as np
import pandas as pd
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr, chi2_contingency
from sklearn.ensemble import RandomForestRegressor

# ══════════════════════════════════════════
#  LOAD
# ══════════════════════════════════════════
df = pd.read_csv('insurance.csv')

# ══════════════════════════════════════════
#  CLEAN
# ══════════════════════════════════════════
df_cleaned = df.copy()
df_cleaned.drop_duplicates(inplace=True)

df_cleaned['sex']    = df_cleaned['sex'].map({'male': 0, 'female': 1})
df_cleaned['smoker'] = df_cleaned['smoker'].map({'no': 0, 'yes': 1})
df_cleaned.rename(columns={'sex': 'is_female', 'smoker': 'is_smoker'}, inplace=True)

df_cleaned = pd.get_dummies(df_cleaned, columns=['region'])
df_cleaned = df_cleaned.astype(int)

# ══════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════
df_cleaned['bmi_category'] = pd.cut(
    df_cleaned['bmi'],
    bins=[-float('inf'), 18.5, 25, 30, float('inf')],
    labels=['Underweight', 'Normal', 'Overweight', 'Obese']
)
df_cleaned['age_group'] = pd.cut(
    df_cleaned['age'],
    bins=[0, 25, 40, 55, float('inf')],
    labels=['Young', 'Adult', 'Middle_Aged', 'Senior']
)
df_cleaned['risk_score'] = (
    df_cleaned['is_smoker'] * 3 +
    (df_cleaned['bmi'] > 30).astype(int) * 2 +
    (df_cleaned['age'] > 50).astype(int)
)

df_cleaned = pd.get_dummies(df_cleaned, columns=['bmi_category', 'age_group'])
df_cleaned = df_cleaned.astype(int)

# ══════════════════════════════════════════
#  FEATURE SELECTION
# ══════════════════════════════════════════
df_cleaned['charges_bin'] = pd.qcut(df_cleaned['charges'], q=4, labels=False)

FEATURES = [
    'age', 'is_female', 'bmi', 'children', 'is_smoker',
    'risk_score', 'region_southeast', 'bmi_category_Obese', 'age_group_Senior'
]
SCALE_COLS = ['age', 'bmi', 'children', 'risk_score']

final_df = df_cleaned[FEATURES + ['charges']]

# ══════════════════════════════════════════
#  SPLIT
# ══════════════════════════════════════════
X = final_df.drop('charges', axis=1)
y = final_df['charges']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ══════════════════════════════════════════
#  SCALE
# ══════════════════════════════════════════
scaler = StandardScaler()
X_train = X_train.copy()
X_test  = X_test.copy()
X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
X_test[SCALE_COLS]  = scaler.transform(X_test[SCALE_COLS])

# ══════════════════════════════════════════
#  NUMPY ARRAYS
# ══════════════════════════════════════════
X_train_np = np.hstack([np.ones((X_train.shape[0], 1)), X_train.values])
X_test_np  = np.hstack([np.ones((X_test.shape[0],  1)), X_test.values])
y_train_np = y_train.values.reshape(-1, 1)
y_test_np  = y_test.values.reshape(-1, 1)

# ══════════════════════════════════════════
#  MODEL — exactly from your notebook
# ══════════════════════════════════════════
def hypothesis(X, theta):
    return X @ theta

def compute_cost(X, y, theta):
    m      = len(y)
    errors = hypothesis(X, theta) - y
    return (1 / (2 * m)) * np.sum(errors ** 2)

def gradient_descent(X, y, theta, learning_rate, num_iterations, snapshot_every=500):
    m            = len(y)
    cost_history = []
    grad_history = []
    snapshots    = []

    for i in range(num_iterations):
        errors   = hypothesis(X, theta) - y
        gradient = (1 / m) * (X.T @ errors)
        theta    = theta - learning_rate * gradient

        cost = compute_cost(X, y, theta)
        cost_history.append(cost)
        grad_history.append(np.linalg.norm(gradient))

        if i % snapshot_every == 0 or i == num_iterations - 1:
            snapshots.append((i + 1, theta.copy()))

    return theta, cost_history, grad_history, snapshots

# ══════════════════════════════════════════
#  TRAIN
# ══════════════════════════════════════════
print("Training model...")
theta_init     = np.zeros((X_train_np.shape[1], 1))
learning_rate  = 0.05
num_iterations = 5000

theta, cost_history, grad_history, snapshots = gradient_descent(
    X_train_np, y_train_np, theta_init, learning_rate, num_iterations
)

# ══════════════════════════════════════════
#  EVALUATE
# ══════════════════════════════════════════
y_pred  = hypothesis(X_test_np, theta).flatten()
y_true  = y_test_np.flatten()

mse    = (1 / len(y_true)) * np.sum((y_pred - y_true) ** 2)
rmse   = np.sqrt(mse)
mae    = (1 / len(y_true)) * np.sum(np.abs(y_pred - y_true))
ss_res = np.sum((y_true - y_pred) ** 2)
ss_tot = np.sum((y_true - y_true.mean()) ** 2)
r2     = 1 - ss_res / ss_tot

print(f"  RMSE : {rmse:,.2f}")
print(f"  MAE  : {mae:,.2f}")
print(f"  R²   : {r2:.4f}")

# ══════════════════════════════════════════
#  SAVE
# ══════════════════════════════════════════
os.makedirs('models', exist_ok=True)

with open('models/model.pkl',  'wb') as f:
    pickle.dump(theta, f)

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('models/metadata.pkl', 'wb') as f:
    pickle.dump({
        'features':     FEATURES,
        'scale_cols':   SCALE_COLS,
        'metrics':      {'rmse': round(rmse,2), 'mae': round(mae,2), 'r2': round(r2,4)},
        'cost_history': cost_history,
        'grad_history': grad_history,
    }, f)

print("Models saved to /models/")