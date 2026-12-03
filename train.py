import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler

df = pd.read_csv('dataset/creditcard.csv')

creditcard_df = df.copy()
creditcard_df['Amount'] = RobustScaler().fit_transform(creditcard_df['Amount'].to_numpy().reshape(-1, 1))
creditcard_df['Time'] = MinMaxScaler().fit_transform(creditcard_df[['Time']])

creditcard_df = creditcard_df.sample  (frac=1, random_state=1)

print(creditcard_df)
