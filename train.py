import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

df = pd.read_csv('dataset/creditcard.csv')

creditcard_df = df.copy()
creditcard_df['Amount'] = RobustScaler().fit_transform(creditcard_df['Amount'].to_numpy().reshape(-1, 1))
creditcard_df['Time'] = MinMaxScaler().fit_transform(creditcard_df[['Time']])

creditcard_df = creditcard_df.sample  (frac=1, random_state=1)

train_np, val_np, test_np = creditcard_df[:240000], creditcard_df[240000:260000], creditcard_df[260000:]
train_np['Class'].value_counts(), val_np['Class'].value_counts(), test_np['Class'].value_counts(),

train_np, val_np, test_np = train_np.to_numpy(), val_np.to_numpy(), test_np.to_numpy()

X_train, y_train = train_np[:, :-1], train_np[:, -1]
X_test, y_test = test_np[:, :-1], test_np[:, -1]
X_val, y_val = val_np[:, :-1], val_np[:, -1]
X_train.shape, y_train.shape, X_test.shape, y_test.shape, X_val.shape, y_val.shape

lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)
print(lr_model.score(X_test, y_test))

print(classification_report(y_val, lr_model.predict(X_val), target_names=['Not Fraud', 'Fraud']))