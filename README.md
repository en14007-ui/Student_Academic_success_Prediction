# Predicting Student Academic Success Based on Social and Demographic Data

**Author:** Nurmukhamed Emilbekov

---

## 1. Introduction and Problem Description
In this project, I explore variables that influence a student's final grade besides previous grades and examine how social factors affect academic performance. This project uses the **Student Alcohol Consumption** dataset from the UCI Machine Learning Repository (via Kaggle), which collected survey data from two Portuguese high schools. While the original dataset studied how social life and study habits relate to alcohol use, this project uses the data to answer a clear binary question: **Can we predict if a student will pass or fail their Math class using only their background and daily habits?**

The goal is to predict a binary outcome:
* **`pass = 1`**: Student's final grade (`G3`) is **10 or higher** (on a 0–20 scale).
* **`pass = 0`**: Student's final grade (`G3`) is **below 10**.

Earlier term grades (`G1` and `G2`) are completely removed from the features. Keeping past test scores would allow the model to rely on prior grades rather than measuring how lifestyle, family, and study habits impact final outcomes. In real schools, spotting at-risk students at the start of the academic year using background and behavioral factors enables educators to offer early tutoring and support before grades drop.

---

## 2. Data Description
The dataset comes from [Kaggle (Student Alcohol Consumption — `student-mat.csv`)](https://www.kaggle.com/datasets/uciml/student-alcohol-consumption/data) and combines school records with student surveys.

* **Size:** 395 students (rows) and 33 variables (columns)
* **Data Quality:** 0 missing values
* **Feature Types:** 17 categorical columns and 16 numerical columns
* **Target Balance:** Slightly imbalanced — **265 passed (~67%)** and **130 failed (~33%)**

### 2.1 Feature Categories
* **Student Attributes:** `school`, `sex`, `age`, `address` (urban/rural), `health`
* **Family Background:** `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `guardian`, `famrel`, `famsup`
* **School and Study Habits:** `reason`, `traveltime`, `studytime`, `failures`, `schoolsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `absences`
* **Social Life:** `romantic`, `freetime`, `goout`, `Dalc` (workday alcohol), `Walc` (weekend alcohol)
* **Grades (Target & Removed Features):** `G1` (excluded), `G2` (excluded), `G3` (used to build `pass` target, then excluded)

### 2.2 Sample of the Raw Data

| school | sex | age | studytime | failures | Dalc | Walc | absences | G1 *(Excluded)* | G2 *(Excluded)* | G3 *(Target)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GP | F | 18 | 2 | 0 | 1 | 1 | 6 | 5 | 6 | 6 |
| GP | F | 17 | 2 | 0 | 1 | 1 | 4 | 5 | 5 | 6 |
| GP | F | 15 | 2 | 3 | 2 | 3 | 10 | 7 | 8 | 10 |

---

## 3. Methodology and Algorithm Selection
This project builds on the Kaggle notebook [Classic ML models for the StAlcoCons dataset](https://www.kaggle.com/code/drevisor/classic-ml-models-for-the-stalcocons-dataset) by `drevisor`. Because 67% of students pass, a naive baseline predicting that "everyone passes" achieves 67% accuracy. The objective is to beat this **67% baseline** while prioritizing the identification of students at risk of failing.

### 3.1 Models from Reference Work
* **Logistic Regression:** Calculates a student's probability of passing (`G3 >= 10`) using weighted feature coefficients. Positive habits (e.g., higher study time, desire for higher education) increase pass probability, while risk factors (e.g., past failures, high absences) decrease it.
* **Decision Tree Classifier:** Splits students into "Pass" or "Fail" groups through a sequence of feature-based rules, constrained by depth and minimum leaf size to prevent overfitting.

### 3.2 Model Added for Comparison
* **K-Nearest Neighbors (KNN):** Classifies a student based on the outcomes of the *k* most similar students in the scaled feature space.

---

## 4. Experimental Setup and Evaluation
The pipeline is implemented in Python (`predict_academic_success.py`) using `pandas` and `scikit-learn`:

1. **Preprocessing:** Dropped `G1`, `G2`, and `G3`, one-hot encoded categorical variables (`pd.get_dummies(drop_first=True)`), and standardized all features (`StandardScaler`).
2. **Train/Test Split:** 80% training set (**316 students**) and 20% unseen test set (**79 students**) with `random_state=42`.
3. **Hyperparameter Tuning (`GridSearchCV`):** Used 5-fold cross-validation optimizing specifically for **Fail F1-Score (`pos_label=0`)** so models prioritize catching failing students.
4. **Evaluation Metrics:**
   * **Accuracy:** Overall percentage of correct predictions.
   * **Fail Precision (`pos_label=0`):** Share of predicted at-risk students who actually failed.
   * **Fail Recall (`pos_label=0`):** Share of actual failing students successfully caught by the model.
   * **Fail F1-Score (`pos_label=0`):** Harmonic mean of Fail Precision and Fail Recall.
   * **ROC AUC:** Overall ability to distinguish passing vs. failing students across thresholds.

---

## 5. Results and Discussion

### Best Hyperparameters (5-Fold CV)
* **Logistic Regression:** `{'C': 1}`
* **Decision Tree:** `{'max_depth': None, 'min_samples_leaf': 10}`
* **K-Nearest Neighbors:** `{'n_neighbors': 5, 'weights': 'uniform'}`

### Test Set Performance

| Model | Accuracy | Fail Precision | Fail Recall | Fail F1-Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 70.89% | 61.11% | **40.74%** | **48.89%** | **73.79%** |
| **Decision Tree** | **73.42%** | **71.43%** | 37.04% | 48.78% | 69.34% |
| **K-Nearest Neighbors** | 62.03% | 36.36% | 14.81% | 21.05% | 46.37% |

### Key Findings
* **Logistic Regression Is Best at Catching At-Risk Students:** While Decision Tree had slightly higher overall accuracy (73.42%), Logistic Regression achieved the highest **Fail Recall (40.74%)**, **Fail F1-Score (48.89%)**, and **ROC AUC (73.79%)**, outperforming the reference notebook (~66% accuracy, 69% AUC) through regularized tuning (`C=1`).
* **Decision Tree Gives the Most Reliable Warnings:** Beating the 67% baseline by over 6 percentage points (**73.42% accuracy**), the Decision Tree achieved **71.43% Fail Precision**—when it flags a student as at-risk, it is right over 70% of the time.
* **KNN Struggled in High-Dimensional Space:** KNN performed below the 67% baseline (62.03% accuracy, 14.81% Fail Recall) due to distance dilution across 30+ one-hot encoded social and lifestyle features.

---

## 6. Conclusion and Future Work
Social, demographic, and behavioral data alone—without any prior grades—can beat the 67% baseline and identify at-risk students early in the school year. However, under the default 50% probability threshold, the models still miss roughly 60% of failing students.

**Future Improvements:**
* **Threshold Tuning:** Lowering the classification cutoff (e.g., flagging students at a 35% risk of failing instead of 50%) would capture significantly more struggling students. In an educational setting, inviting a borderline passing student to extra tutoring carries minimal downside compared to missing a student who truly needs help.
* **Class Balancing & Ensembles:** Testing `class_weight='balanced'` and tree ensembles (Random Forest, Gradient Boosting) to further boost Fail Recall.

---

## 7. How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com<your-username>/Student_Academic_success_Prediction.git
   cd Student_Academic_success_Prediction
   ```
2. Install dependencies:
   ```bash
   pip install pandas scikit-learn tabulate
   ```
3. Run the script:
   ```bash
   python main.py
   ```
