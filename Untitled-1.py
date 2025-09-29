import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("iris.data.csv", header=None)
df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]

X = df.drop("species", axis=1)
y = df["species"]

# Split dataset 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

print("✅ Training samples:", len(X_train))
print("✅ Testing samples :", len(X_test))
print()

# CART (Decision Tree) 
cart = DecisionTreeClassifier(random_state=42)
cart.fit(X_train, y_train)
cart_preds = cart.predict(X_test)

cart_acc = accuracy_score(y_test, cart_preds)
cart_cm = confusion_matrix(y_test, cart_preds)

print("CART Decision Tree Results")
print("Accuracy:", round(cart_acc, 4))
print("Confusion Matrix:\n", cart_cm)

print("\nExplanation of CART Confusion Matrix:")
print(f"- Setosa: {cart_cm[0][0]} correct, {cart_cm[0][1]+cart_cm[0][2]} misclassified")
print(f"- Versicolor: {cart_cm[1][1]} correct, {cart_cm[1][0]+cart_cm[1][2]} misclassified")
print(f"- Virginica: {cart_cm[2][2]} correct, {cart_cm[2][0]+cart_cm[2][1]} misclassified")
print()

# KNN 
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_preds = knn.predict(X_test)

knn_acc = accuracy_score(y_test, knn_preds)
knn_cm = confusion_matrix(y_test, knn_preds)

print("K-Nearest Neighbors Results")
print("Accuracy:", round(knn_acc, 4))
print("Confusion Matrix:\n", knn_cm)


print("\nExplanation of KNN Confusion Matrix:")
print(f"- Setosa: {knn_cm[0][0]} correct, {knn_cm[0][1]+knn_cm[0][2]} misclassified")
print(f"- Versicolor: {knn_cm[1][1]} correct, {knn_cm[1][0]+knn_cm[1][2]} misclassified")
print(f"- Virginica: {knn_cm[2][2]} correct, {knn_cm[2][0]+knn_cm[2][1]} misclassified")
print()

#Final Comparison 
print("Final Comparison")
print("CART Accuracy :", round(cart_acc, 4))
print("KNN Accuracy  :", round(knn_acc, 4))

if knn_acc > cart_acc:
    print("KNN performed better on this dataset.")
elif knn_acc < cart_acc:
    print("CART performed better on this dataset.")
else:
    print("Both models performed equally well.")
