import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv("activity_dataset.csv")

print("Dataset Shape:", data.shape)
print(data.head())

# Convert categorical columns to numeric
le = LabelEncoder()

for column in data.columns:
    data[column] = le.fit_transform(data[column])

print("\nAfter Encoding:\n", data.head())

# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

# Apply KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

# Accuracy
print("\nAccuracy:", accuracy_score(y_test, y_pred))