import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "hospital_heart_disease.csv")
    model_dir = os.path.join(base_dir, "model")
    os.makedirs(model_dir, exist_ok=True)

    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Class distribution:\n{df['heart_disease'].value_counts(normalize=True)}")

    # Feature definitions
    target_col = "heart_disease"
    cat_cols = ["sex", "smoker", "diabetes", "family_history"]
    num_cols = ["age", "blood_pressure", "cholesterol", "bmi", "physical_activity", "stress_level"]

    X = df[cat_cols + num_cols]
    y = df[target_col]

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols)
        ]
    )

    # Train / test split with stratify
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_split=4, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Support Vector Classifier": SVC(probability=True, kernel="rbf", C=1.0, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42)
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_model_name = None
    best_score = -1.0
    best_pipeline = None

    for name, clf in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])

        # 5-fold CV on train set
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["accuracy", "f1", "roc_auc", "precision", "recall"]
        )

        # Fit on full train set
        pipe.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test)[:, 1]
            auc_val = float(roc_auc_score(y_test, y_prob))
        else:
            auc_val = 0.0

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()

        cv_acc_mean = float(cv_res["test_accuracy"].mean())
        cv_f1_mean = float(cv_res["test_f1"].mean())
        cv_auc_mean = float(cv_res["test_roc_auc"].mean())

        results[name] = {
            "test_accuracy": acc,
            "test_precision": prec,
            "test_recall": rec,
            "test_f1": f1,
            "test_roc_auc": auc_val,
            "cv_accuracy_mean": cv_acc_mean,
            "cv_accuracy_std": float(cv_res["test_accuracy"].std()),
            "cv_f1_mean": cv_f1_mean,
            "cv_auc_mean": cv_auc_mean,
            "confusion_matrix": cm
        }

        print(f"[{name}] Test Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc_val:.4f} | CV Acc: {cv_acc_mean:.4f}")

        # Choose best based on test F1 and test Accuracy
        combined_score = 0.5 * f1 + 0.5 * acc
        if combined_score > best_score:
            best_score = combined_score
            best_model_name = name
            best_pipeline = pipe

    print(f"\n>>> Best Performing Model: {best_model_name} (Combined Score: {best_score:.4f})")

    # Train best model pipeline on full dataset for final deployment
    final_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", models[best_model_name])
    ])
    final_pipeline.fit(X, y)

    # Save model pipeline
    model_save_path = os.path.join(model_dir, "heart_disease_model.joblib")
    joblib.dump(final_pipeline, model_save_path)
    print(f"Saved trained pipeline to: {model_save_path}")

    # Extract feature names & importances if available
    feature_names = []
    # get cat feature names
    cat_encoder = final_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_features = list(cat_encoder.get_feature_names_out(cat_cols))
    all_features = num_cols + cat_features

    feature_importances = {}
    clf_step = final_pipeline.named_steps["classifier"]
    if hasattr(clf_step, "feature_importances_"):
        importances = clf_step.feature_importances_
        for f, imp in zip(all_features, importances):
            feature_importances[f] = float(imp)
    elif hasattr(clf_step, "coef_"):
        coefs = clf_step.coef_[0]
        for f, c in zip(all_features, coefs):
            feature_importances[f] = float(c)

    metadata = {
        "best_model": best_model_name,
        "features": {
            "numerical": num_cols,
            "categorical": cat_cols,
            "all_encoded_features": all_features
        },
        "target": target_col,
        "dataset_summary": {
            "total_samples": int(len(df)),
            "positive_samples": int((df[target_col] == 1).sum()),
            "negative_samples": int((df[target_col] == 0).sum()),
            "prevalence_rate": float(df[target_col].mean())
        },
        "feature_importances": feature_importances
    }

    with open(os.path.join(model_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(model_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training and evaluation completed successfully!")

if __name__ == "__main__":
    main()
