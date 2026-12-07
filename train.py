import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, average_precision_score, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, train_test_split
import matplotlib.pyplot as plt

df = pd.read_csv('dataset/creditcard.csv')

creditcard_df = df.copy()

X_temp, X_test, y_temp, y_test = train_test_split(
    creditcard_df.drop('Class', axis=1), creditcard_df['Class'], test_size=0.10, random_state=1, stratify=creditcard_df['Class']
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1, random_state=1, stratify=y_temp
)

models = {
    'Random Forest': RandomForestClassifier(random_state=1,n_estimators=500, max_depth=20, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', class_weight=''),
}
param_grid = {
    'Random Forest': {
        'model__n_estimators': [100, 200, 500],
        'model__max_depth': [None, 10, 20], 
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf': [1, 2, 4],
        'model__max_features': ['sqrt', 'log2'],
        'model__class_weight': ['balanced', None]
    } 
}

THRESHOLD = 0.3

for model_name, model in models.items():
    pipeline = Pipeline(steps=[
        ('model', model)
    ])
    
    grid = RandomizedSearchCV(pipeline, param_grid[model_name], n_iter=20, cv=5, scoring='average_precision', n_jobs=-1, verbose=2, random_state=1) 
    grid.fit(X_train, y_train)  
    
    print(f"Best parameters for {model_name}: {grid.best_params_}")
    print(f"Best cross-validation score for {model_name}: {grid.best_score_:.4f}")
    
    print(f"Model: {model_name}")
    for set_name, X_set, y_set in [('Validation', X_val, y_val), ('Test', X_test, y_test)]:
        y_proba = pipeline.predict_proba(X_set)[:, 1]
        y_pred = (y_proba >= THRESHOLD).astype(int)

        print(f"\n{set_name}")
        print(f"PR-AUC (Average Precision): {average_precision_score(y_set, y_proba):.4f}")
        print(classification_report(y_set, y_pred))
        
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Not fraud", "Fraud"]).plot()
        plt.title(f"{model_name} - {set_name} Confusion Matrix")
        plt.show()
    joblib.dump(pipeline, 'fraud_model.joblib')