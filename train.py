import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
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
    'Random Forest': RandomForestClassifier(random_state=1,n_estimators=100, max_depth=20, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', n_jobs=1),
}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    
    cv = StratifiedKFold(n_splits = 3, shuffle = True, random_state= 1) 
    val_proba = cross_val_predict(model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, val_proba)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    THRESHOLD = thresholds[f1.argmax()]
    print(f"Best threshold: {THRESHOLD:.3f}")

    print(f"Model: {model_name}")
    for set_name, X_set, y_set in [('Validation', X_val, y_val), ('Test', X_test, y_test)]:
        y_proba = model.predict_proba(X_set)[:, 1]
        y_pred = (y_proba >= THRESHOLD).astype(int)

        print(f"\n{set_name}")
        print(f"PR-AUC (Average Precision): {average_precision_score(y_set, y_proba):.4f}")
        print(classification_report(y_set, y_pred))
        
        cm = confusion_matrix(y_set, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Not fraud", "Fraud"]).plot()
        plt.title(f"{model_name} - {set_name} Confusion Matrix")
        plt.show()
joblib.dump({'model' :model,'threshold': float(THRESHOLD)} ,'fraud_model.joblib')