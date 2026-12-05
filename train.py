import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
import xgboost

df = pd.read_csv('dataset/creditcard.csv')

creditcard_df = df.copy()

X_temp, X_test, y_temp, y_test = train_test_split(
    creditcard_df.drop('Class', axis=1), creditcard_df['Class'], test_size=0.10, random_state=1, stratify=creditcard_df['Class']
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1, random_state=1, stratify=y_temp
)
    
ct = ColumnTransformer(
    transformers=[
        ('time', MinMaxScaler(), ['Time']),
        ('amount', RobustScaler(), ['Amount'])
    ],
    remainder='passthrough'
)

models = Model = {
    'Logistic Regression' : LogisticRegression(random_state=1),
    'Random Forest' : RandomForestClassifier(random_state=1),
    'XGBoost' : xgboost.XGBClassifier()
}

for model_name, Model in Model.items():
    pipeline = Pipeline(steps=[
        ('preprocessor', ct),
        ('model', Model),
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
    pr_auc_proba = pipeline.predict_proba(X_val)
    
    print(f"Model: {model_name}")
    pr_auc = average_precision_score(y_val, pr_auc_proba[:, 1])
    print(f"PR-AUC (Average Precision): {pr_auc:.4f}") 
    print(classification_report(y_val, y_pred))