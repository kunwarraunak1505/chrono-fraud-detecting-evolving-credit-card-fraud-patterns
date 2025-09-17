import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, accuracy_score

# Generate synthetic transaction data
np.random.seed(42)
n_samples = 1000
transactions = pd.DataFrame({
    'amount': np.random.uniform(10, 1000, n_samples),
    'time': pd.to_datetime(np.random.randint(0, 1000, n_samples), unit='D'),
    'location': np.random.choice(['A', 'B', 'C'], n_samples),
    'fraud': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]) # 5% fraud rate
})

# Feature Engineering (Simple example - expand for real-world scenarios)
transactions['day_of_week'] = transactions['time'].dt.dayofweek
transactions['hour_of_day'] = transactions['time'].dt.hour
transactions = pd.get_dummies(transactions, columns=['location'], prefix='location')

# Data Splitting
X = transactions.drop(['fraud', 'time'], axis=1)
y = transactions['fraud']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training (Isolation Forest - suitable for anomaly detection)
model = IsolationForest(contamination='auto', random_state=42)
model.fit(X_train)

# Prediction
y_pred = model.predict(X_test)
y_pred = [1 if label == -1 else 0 for label in y_pred] # Convert to binary labels

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")


#Note: This is a simplified example.  Real-world fraud detection requires significantly more sophisticated feature engineering, model selection, and evaluation techniques.  Consider using more advanced models like Autoencoders, LSTM networks, or other ensemble methods for better performance.  Robust handling of imbalanced datasets is also crucial.  This example serves as a basic framework.