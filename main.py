import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer


# 1. Load data and create Pass (1) / Fail (0) target
df = pd.read_csv('student-mat.csv')
df['pass'] = (df['G3'] >= 10).astype(int)


# 2. Drop grades so we only predict from student habits/social info
X = df.drop(columns=['G1', 'G2', 'G3', 'pass'])
y = df['pass']


# 3. Convert text categories into numbers and split 80% Train / 20% Test
X = pd.get_dummies(X, drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 4. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 5. Tell GridSearch to optimize specifically for catching Failing (0) students
fail_f1_scorer = make_scorer(f1_score, pos_label=0)


param_grids = {
   "Logistic Regression": {
       "model": LogisticRegression(random_state=42, max_iter=1000),
       "params": {'C': [0.01, 0.1, 1, 10, 100]}
   },
   "Decision Tree": {
       "model": DecisionTreeClassifier(random_state=42),
       "params": {'max_depth': [3, 5, 7, 9, None], 'min_samples_leaf': [2, 4, 6, 8, 10]}
   },
   "K-Nearest Neighbors": {
       "model": KNeighborsClassifier(),
       "params": {'n_neighbors': [3, 5, 7, 9, 11, 15], 'weights': ['uniform', 'distance']}
   }
}


# 6. Tune with 5-Fold Cross-Validation and Test on unseen data
results = []
print("--- Best Hyperparameters Found ---")
for name, config in param_grids.items():
   grid = GridSearchCV(config["model"], config["params"], cv=5, scoring=fail_f1_scorer, n_jobs=-1)
   grid.fit(X_train_scaled, y_train)


   best_model = grid.best_estimator_
   print(f"{name}: {grid.best_params_}")


   y_pred = best_model.predict(X_test_scaled)
   y_prob = best_model.predict_proba(X_test_scaled)[:, 1]


   results.append({
       "Model": name,
       "Accuracy": accuracy_score(y_test, y_pred),
       "Fail Precision": precision_score(y_test, y_pred, pos_label=0),
       "Fail Recall": recall_score(y_test, y_pred, pos_label=0),
       "Fail F1-Score": f1_score(y_test, y_pred, pos_label=0),
       "ROC AUC": roc_auc_score(y_test, y_prob)
   })


# 7. Print final table
print("\n--- Final Model Metrics on Test Set ---")
results_df = pd.DataFrame(results)
for col in ["Accuracy", "Fail Precision", "Fail Recall", "Fail F1-Score", "ROC AUC"]:
   results_df[col] = (results_df[col] * 100).round(2).astype(str) + '%'


print(results_df.to_markdown(index=False))
