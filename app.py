import os
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def train_and_save():
    df = pd.read_csv('insurance.csv')

    df_cleaned = df.copy()
    df_cleaned.drop_duplicates(inplace=True)
    df_cleaned['sex']    = df_cleaned['sex'].map({'male': 0, 'female': 1})
    df_cleaned['smoker'] = df_cleaned['smoker'].map({'no': 0, 'yes': 1})
    df_cleaned.rename(columns={'sex': 'is_female', 'smoker': 'is_smoker'}, inplace=True)
    df_cleaned = pd.get_dummies(df_cleaned, columns=['region'])
    df_cleaned = df_cleaned.astype(int)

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
    df_cleaned['charges_bin'] = pd.qcut(df_cleaned['charges'], q=4, labels=False)

    FEATURES   = ['age', 'is_female', 'bmi', 'children', 'is_smoker',
                  'risk_score', 'region_southeast', 'bmi_category_Obese', 'age_group_Senior']
    SCALE_COLS = ['age', 'bmi', 'children', 'risk_score']

    X = df_cleaned[FEATURES]
    y = df_cleaned['charges']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler  = StandardScaler()
    X_train = X_train.copy()
    X_test  = X_test.copy()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS]  = scaler.transform(X_test[SCALE_COLS])

    X_train_np = np.hstack([np.ones((X_train.shape[0], 1)), X_train.values])
    X_test_np  = np.hstack([np.ones((X_test.shape[0],  1)), X_test.values])
    y_train_np = y_train.values.reshape(-1, 1)
    y_test_np  = y_test.values.reshape(-1, 1)

    def hypothesis(X, theta):
        return X @ theta

    def compute_cost(X, y, theta):
        m = len(y)
        return (1/(2*m)) * np.sum((hypothesis(X, theta) - y)**2)

    def gradient_descent(X, y, theta, lr, iters):
        m = len(y)
        cost_history, grad_history = [], []
        for _ in range(iters):
            errors   = hypothesis(X, theta) - y
            gradient = (1/m) * (X.T @ errors)
            theta    = theta - lr * gradient
            cost_history.append(compute_cost(X, y, theta))
            grad_history.append(np.linalg.norm(gradient))
        return theta, cost_history, grad_history

    theta_init = np.zeros((X_train_np.shape[1], 1))
    theta, cost_history, grad_history = gradient_descent(
        X_train_np, y_train_np, theta_init, lr=0.05, iters=5000
    )

    y_pred  = hypothesis(X_test_np, theta).flatten()
    y_true  = y_test_np.flatten()
    mse     = np.mean((y_pred - y_true)**2)
    rmse    = np.sqrt(mse)
    mae     = np.mean(np.abs(y_pred - y_true))
    ss_res  = np.sum((y_true - y_pred)**2)
    ss_tot  = np.sum((y_true - y_true.mean())**2)
    r2      = 1 - ss_res / ss_tot

    os.makedirs('models', exist_ok=True)
    with open('models/model.pkl',    'wb') as f: pickle.dump(theta, f)
    with open('models/scaler.pkl',   'wb') as f: pickle.dump(scaler, f)
    with open('models/metadata.pkl', 'wb') as f:
        pickle.dump({
            'metrics':      {'rmse': round(rmse,2), 'mae': round(mae,2), 'r2': round(r2,4)},
            'cost_history': cost_history,
            'grad_history': grad_history,
        }, f)

# ── Auto train if models don't exist ──
if not os.path.exists('models/model.pkl'):
    with st.spinner('Training model... please wait 30 seconds'):
        train_and_save()

@st.cache_resource
def load_model():
    with open('models/model.pkl',    'rb') as f: theta    = pickle.load(f)
    with open('models/scaler.pkl',   'rb') as f: scaler   = pickle.load(f)
    with open('models/metadata.pkl', 'rb') as f: metadata = pickle.load(f)
    return theta, scaler, metadata

theta, scaler, metadata = load_model()