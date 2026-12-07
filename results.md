(Weighted Models)
Model: Logistic Regression
PR-AUC (Average Precision): 0.7306
              precision    recall  f1-score   support

           0       1.00      0.98      0.99     25589
           1       0.06      0.95      0.12        44

    accuracy                           0.97     25633
   macro avg       0.53      0.96      0.55     25633
weighted avg       1.00      0.97      0.99     25633

Model: Random Forest
PR-AUC (Average Precision): 0.8550
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     25589
           1       0.86      0.86      0.86        44

    accuracy                           1.00     25633
   macro avg       0.93      0.93      0.93     25633
weighted avg       1.00      1.00      1.00     25633

Model: XGBoost
PR-AUC (Average Precision): 0.7721
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     25589
           1       0.86      0.82      0.84        44

    accuracy                           1.00     25633
   macro avg       0.93      0.91      0.92     25633
weighted avg       1.00      1.00      1.00     25633
-----------------------------------------------------
(No Weight)
Model: Logistic Regression
PR-AUC (Average Precision): 0.7803
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     25589
           1       0.84      0.61      0.71        44

    accuracy                           1.00     25633
   macro avg       0.92      0.81      0.86     25633
weighted avg       1.00      1.00      1.00     25633

Model: Random Forest
PR-AUC (Average Precision): 0.8370
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     25589
           1       0.88      0.84      0.86        44

    accuracy                           1.00     25633
   macro avg       0.94      0.92      0.93     25633
weighted avg       1.00      1.00      1.00     25633

Model: XGBoost
PR-AUC (Average Precision): 0.7721
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     25589
           1       0.86      0.82      0.84        44

    accuracy                           1.00     25633
   macro avg       0.93      0.91      0.92     25633
weighted avg       1.00      1.00      1.00     25633


I chose random forest
------------------------------------------------------------------------------
CV Score: 
Best cross-validation score for Random Forest: 0.8393


Model: Random Forest(With tuning and 0.3 threshold)

Validation
PR-AUC (Average Precision): 0.8503
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     25589
           1       0.36      0.91      0.52        44

    accuracy                           1.00     25633
   macro avg       0.68      0.95      0.76     25633
weighted avg       1.00      1.00      1.00     25633


Test
PR-AUC (Average Precision): 0.9017
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     28432
           1       0.39      0.94      0.55        49

    accuracy                           1.00     28481
   macro avg       0.69      0.97      0.77     28481
weighted avg       1.00      1.00      1.00     28481
-------------------------------------------------------------------------------
Results after tuning threshold on the validation set.

Model: Random Forest

Validation
PR-AUC (Average Precision): 0.8570
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     25589
           1       0.87      0.91      0.89        44

    accuracy                           1.00     25633
   macro avg       0.93      0.95      0.94     25633
weighted avg       1.00      1.00      1.00     25633


Test
PR-AUC (Average Precision): 0.8981
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     28432
           1       0.86      0.90      0.88        49

    accuracy                           1.00     28481
   macro avg       0.93      0.95      0.94     28481
weighted avg       1.00      1.00      1.00     28481
