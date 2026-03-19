import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import pickle

data = pd.read_csv("data/Housing.csv")
print("First 5 rows of the dataset:")
print(data.head())

print("\nDataset info : ")
print(data.info())

print("\nSummary statistics of the dataset:")
print(data.describe())

#conver yes/no columns
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_cols:
    data[col] = data[col].map({'yes': 1, 'no': 0})

data['furnishingstatus'] = data['furnishingstatus'].map({'furnished': 2, 'semi-furnished': 1, 'unfurnished': 0})

print("\nAfter Encoding : ")
print(data.head())

#feature and target
x = data.drop('price', axis=1)
y = data['price']

#split data
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#apply scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#create model
model = KNeighborsRegressor(n_neighbors=5)

model.fit(X_train, y_train)

#predict
predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Training Completed.")
print("MSE : ", mse)
print("R2 Score : ", r2)

#save model
pickle.dump(model, open("model/housemodel.pkl", "wb"))

#save scaler
pickle.dump(scaler, open("model/scaler.pkl", "wb"))

print("\n Model and Scaler saved Successfully.")