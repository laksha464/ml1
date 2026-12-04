import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer

df = pd.read_csv('dataset/creditcard.csv')

creditcard_df = df.copy()

X_temp, X_test, y_temp, y_test = train_test_split(
    creditcard_df.drop('Class', axis=1), creditcard_df['Class'], test_size=0.10, random_state=1, stratify=creditcard_df['Class']
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1, random_state=1, stratify=y_temp
)

print(X_train.shape, y_train.shape, X_test.shape, y_test.shape, X_val.shape, y_val.shape)
print(y_train.sum(), y_test.sum(), y_val.sum())

ct = ColumnTransformer(
    transformers=[
        ('time', MinMaxScaler(), ['Time']),
        ('amount', RobustScaler(), ['Amount'])
    ],
    remainder='passthrough'
)

pipeline = Pipeline(steps=[
    ('preprocessor', ct),
    ('model', LogisticRegression(max_iter=1000, class_weight='balanced'))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_val)

print(classification_report(y_val, y_pred))