import pandas as pd

df = pd.read_csv("customer_data.csv")

print(df.head())
X = df[["Age", "Salary"]]

y = df["Purchased"]

print(X.head())
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()

print(model)
model.fit(X_train, y_train)

print("Random Forest Training Completed")

predictions = model.predict(X_test)

print(predictions)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, predictions)

print(cm)

from sklearn.metrics import precision_score

precision = precision_score(y_test, predictions)

print("Precision:", precision)

from sklearn.metrics import recall_score

recall = recall_score(y_test, predictions)

print("Recall:", recall)

from sklearn.metrics import f1_score

f1 = f1_score(y_test, predictions)

print("F1 Score:", f1)
predictions = model.predict(X_test)

print(predictions)
print("Accuracy:", accuracy_score(y_test, predictions))
print(confusion_matrix(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))



new_customer = pd.DataFrame(
    [[32, 65000]],
    columns=["Age", "Salary"]
)

prediction = model.predict(new_customer)

print(prediction)

importance = model.feature_importances_

print("Feature Importance:", importance)