import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample banking transaction data
data = {
    'amount': [100, 5000, 200, 7000, 150, 9000, 300],
    'transaction_type': [0, 1, 0, 1, 0, 1, 0],  # 0 = normal, 1 = suspicious
    'is_fraud': [0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Features and target
X = df[['amount', 'transaction_type']]
y = df['is_fraud']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ML model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
