import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.metrics import classification_report, average_precision_score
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

ct = ColumnTransformer(
    transformers=[
        ('time', MinMaxScaler(), ['Time']),
        ('amount', RobustScaler(), ['Amount'])
    ],
    remainder='passthrough'
)

models = {
    'Random Forest': RandomForestClassifier(random_state=1, class_weight='balanced'),
}

THRESHOLD = 0.2

for model_name, model in models.items():
    pipeline = Pipeline(steps=[
        ('preprocessor', ct),
        ('model', model),
    ])

    pipeline.fit(X_train, y_train)

    print(f"Model: {model_name}")
    for set_name, X_set, y_set in [('Validation', X_val, y_val), ('Test', X_test, y_test)]:
        y_proba = pipeline.predict_proba(X_set)[:, 1]
        y_pred = (y_proba >= THRESHOLD).astype(int)

        print(f"\n{set_name}")
        print(f"PR-AUC (Average Precision): {average_precision_score(y_set, y_proba):.4f}")
        print(classification_report(y_set, y_pred))

    joblib.dump(pipeline, 'fraud_model.joblib')