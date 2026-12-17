
import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
df = pd.read_csv("titanic.csv")

# Select Features and Target
X = df[['Pclass', 'Sex', 'Parch', 'Ticket', 'Fare', 'Cabin']].copy()
y = df['Survived']

# Handle Missing Values
X['Sex'] = X['Sex'].fillna("Unknown")
X['Ticket'] = X['Ticket'].fillna("Unknown")
X['Cabin'] = X['Cabin'].fillna("Unknown")
X['Fare'] = X['Fare'].fillna(X['Fare'].median())

# Create Encoders
le_sex = LabelEncoder()
le_ticket = LabelEncoder()
le_cabin = LabelEncoder()

# Encode Categorical Columns
X['Sex'] = le_sex.fit_transform(X['Sex'])
X['Ticket'] = le_ticket.fit_transform(X['Ticket'])
X['Cabin'] = le_cabin.fit_transform(X['Cabin'])

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save Model and Encoders
data = {
    'model': model,
    'le_sex': le_sex,
    'le_ticket': le_ticket,
    'le_cabin': le_cabin
}

with open("titanic_model.pkl", "wb") as file:
    pickle.dump(data, file)

print("Model saved successfully!")
