import os
import csv
import math
import random
import json

random.seed(42)

def load_data(filepath):
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                'age': float(row['age']),
                'sex': 1.0 if row['sex'].strip().lower() == 'male' else 0.0,
                'blood_pressure': float(row['blood_pressure']),
                'cholesterol': float(row['cholesterol']),
                'bmi': float(row['bmi']),
                'smoker': 1.0 if row['smoker'].strip().lower() == 'yes' else 0.0,
                'diabetes': 1.0 if row['diabetes'].strip().lower() == 'yes' else 0.0,
                'physical_activity': float(row['physical_activity']),
                'family_history': 1.0 if row['family_history'].strip().lower() == 'yes' else 0.0,
                'stress_level': float(row['stress_level']),
                'heart_disease': int(row['heart_disease'])
            })
    return records

feature_names = [
    'age', 'sex', 'blood_pressure', 'cholesterol', 'bmi',
    'smoker', 'diabetes', 'physical_activity', 'family_history', 'stress_level'
]

def compute_scaler(records, features):
    scaler = {}
    for feat in features:
        vals = [r[feat] for r in records]
        mean = sum(vals) / len(vals)
        variance = sum((x - mean) ** 2 for x in vals) / len(vals)
        std = math.sqrt(variance) if variance > 1e-9 else 1.0
        scaler[feat] = {'mean': mean, 'std': std}
    return scaler

def scale_features(record, scaler, features):
    return [(record[f] - scaler[f]['mean']) / scaler[f]['std'] for f in features]

# --- 1. Logistic Regression with SGD & L2 Penalty ---
class LogisticRegressionPure:
    def __init__(self, lr=0.03, epochs=1200, l2_reg=0.005):
        self.lr = lr
        self.epochs = epochs
        self.l2_reg = l2_reg
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for epoch in range(self.epochs):
            dw = [0.0] * n_features
            db = 0.0
            for i in range(n_samples):
                linear = sum(w * x for w, x in zip(self.weights, X[i])) + self.bias
                pred = 1.0 / (1.0 + math.exp(-max(min(linear, 35.0), -35.0)))
                error = pred - y[i]
                for j in range(n_features):
                    dw[j] += error * X[i][j]
                db += error
            
            for j in range(n_features):
                self.weights[j] -= self.lr * (dw[j] / n_samples + self.l2_reg * self.weights[j])
            self.bias -= self.lr * (db / n_samples)

    def predict_proba(self, X):
        probs = []
        for x in X:
            linear = sum(w * feat for w, feat in zip(self.weights, x)) + self.bias
            p = 1.0 / (1.0 + math.exp(-max(min(linear, 35.0), -35.0)))
            probs.append(p)
        return probs

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

# --- 2. K-Nearest Neighbors ---
class KNNPure:
    def __init__(self, k=7):
        self.k = k
        self.X_train = []
        self.y_train = []

    def fit(self, X, y):
        self.X_train = [list(x) for x in X]
        self.y_train = list(y)

    def predict_proba(self, X):
        probs = []
        for x in X:
            dists = []
            for xt, yt in zip(self.X_train, self.y_train):
                d = sum((a - b) ** 2 for a, b in zip(x, xt))
                dists.append((d, yt))
            dists.sort(key=lambda item: item[0])
            top_k = dists[:self.k]
            p = sum(label for _, label in top_k) / self.k
            probs.append(p)
        return probs

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

# --- 3. Gaussian Naive Bayes ---
class GaussianNBPure:
    def __init__(self):
        self.classes = [0, 1]
        self.class_priors = {}
        self.stats = {}

    def fit(self, X, y):
        n = len(y)
        for c in self.classes:
            X_c = [X[i] for i in range(n) if y[i] == c]
            self.class_priors[c] = len(X_c) / n
            self.stats[c] = []
            for j in range(len(X[0])):
                vals = [row[j] for row in X_c]
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / len(vals)
                var = max(var, 1e-4)
                self.stats[c].append((mean, var))

    def _pdf(self, x, mean, var):
        exponent = math.exp(-((x - mean) ** 2) / (2 * var))
        return (1.0 / math.sqrt(2 * math.pi * var)) * exponent

    def predict_proba(self, X):
        probs = []
        for x in X:
            likelihoods = {}
            for c in self.classes:
                log_prob = math.log(self.class_priors[c])
                for j in range(len(x)):
                    mean, var = self.stats[c][j]
                    p = self._pdf(x[j], mean, var)
                    log_prob += math.log(max(p, 1e-12))
                likelihoods[c] = log_prob
            max_log = max(likelihoods.values())
            exp0 = math.exp(likelihoods[0] - max_log)
            exp1 = math.exp(likelihoods[1] - max_log)
            p1 = exp1 / (exp0 + exp1)
            probs.append(p1)
        return probs

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

# --- 4. Decision Tree ---
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, prob=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.prob = prob

    def is_leaf(self):
        return self.value is not None

class DecisionTreePure:
    def __init__(self, max_depth=4, min_samples_split=8):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        self.root = self._grow_tree(X, y)

    def _gini(self, y):
        n = len(y)
        if n == 0:
            return 0
        p1 = sum(y) / n
        p0 = 1 - p1
        return 1.0 - (p0 ** 2 + p1 ** 2)

    def _best_split(self, X, y):
        best_gini = 999.0
        best_feat, best_thresh = None, None
        n_samples = len(y)
        n_features = len(X[0])

        for feat in range(n_features):
            thresholds = sorted(list(set(row[feat] for row in X)))
            if len(thresholds) > 15:
                step = len(thresholds) // 15
                thresholds = thresholds[::step]
            for thresh in thresholds:
                left_y = [y[i] for i in range(n_samples) if X[i][feat] <= thresh]
                right_y = [y[i] for i in range(n_samples) if X[i][feat] > thresh]
                if len(left_y) == 0 or len(right_y) == 0:
                    continue
                gini_split = (len(left_y) / n_samples) * self._gini(left_y) + (len(right_y) / n_samples) * self._gini(right_y)
                if gini_split < best_gini:
                    best_gini = gini_split
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh

    def _grow_tree(self, X, y, depth=0):
        n_samples = len(y)
        p1 = sum(y) / n_samples if n_samples > 0 else 0.5
        val = 1 if p1 >= 0.5 else 0

        if depth >= self.max_depth or n_samples < self.min_samples_split or len(set(y)) == 1:
            return Node(value=val, prob=p1)

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return Node(value=val, prob=p1)

        left_idx = [i for i in range(n_samples) if X[i][feat] <= thresh]
        right_idx = [i for i in range(n_samples) if X[i][feat] > thresh]

        left_child = self._grow_tree([X[i] for i in left_idx], [y[i] for i in left_idx], depth + 1)
        right_child = self._grow_tree([X[i] for i in right_idx], [y[i] for i in right_idx], depth + 1)
        return Node(feature=feat, threshold=thresh, left=left_child, right=right_child, prob=p1)

    def _predict_row(self, x, node):
        if node.is_leaf():
            return node.value, node.prob
        if x[node.feature] <= node.threshold:
            return self._predict_row(x, node.left)
        return self._predict_row(x, node.right)

    def predict_proba(self, X):
        return [self._predict_row(x, self.root)[1] for x in X]

    def predict(self, X):
        return [self._predict_row(x, self.root)[0] for x in X]

# --- 5. Random Forest ---
class RandomForestPure:
    def __init__(self, n_trees=40, max_depth=5, min_samples_split=6):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        n_samples = len(X)
        for _ in range(self.n_trees):
            indices = [random.randint(0, n_samples - 1) for _ in range(n_samples)]
            sample_X = [X[i] for i in indices]
            sample_y = [y[i] for i in indices]
            tree = DecisionTreePure(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(sample_X, sample_y)
            self.trees.append(tree)

    def predict_proba(self, X):
        all_probs = [tree.predict_proba(X) for tree in self.trees]
        n_samples = len(X)
        avg_probs = []
        for i in range(n_samples):
            p = sum(all_probs[t][i] for t in range(len(self.trees))) / len(self.trees)
            avg_probs.append(p)
        return avg_probs

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

# --- Evaluation Metrics ---
def evaluate(y_true, y_pred, y_prob):
    n = len(y_true)
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    acc = (tp + tn) / n if n > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

    pos = [y_prob[i] for i in range(n) if y_true[i] == 1]
    neg = [y_prob[i] for i in range(n) if y_true[i] == 0]
    if len(pos) > 0 and len(neg) > 0:
        auc = sum(1.0 if p > n_val else (0.5 if p == n_val else 0.0) for p in pos for n_val in neg) / (len(pos) * len(neg))
    else:
        auc = 0.5

    return {
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1': round(f1, 4),
        'roc_auc': round(auc, 4),
        'confusion_matrix': [[tn, fp], [fn, tp]]
    }

def stratified_k_folds(records, k=5):
    pos = [r for r in records if r['heart_disease'] == 1]
    neg = [r for r in records if r['heart_disease'] == 0]
    random.shuffle(pos)
    random.shuffle(neg)
    
    folds = [[] for _ in range(k)]
    for i, r in enumerate(pos):
        folds[i % k].append(r)
    for i, r in enumerate(neg):
        folds[i % k].append(r)
    
    for f in folds:
        random.shuffle(f)
    return folds

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "hospital_heart_disease.csv")
    model_dir = os.path.join(base_dir, "model")
    os.makedirs(model_dir, exist_ok=True)

    records = load_data(data_path)
    print(f"Total clinical records: {len(records)}")
    pos_count = sum(r['heart_disease'] for r in records)
    print(f"Positive cases (Heart Disease = 1): {pos_count} ({pos_count/len(records)*100:.1f}%)")
    print(f"Negative cases (Heart Disease = 0): {len(records) - pos_count} ({(len(records) - pos_count)/len(records)*100:.1f}%)")

    # Stratified 80/20 train/test split
    pos_records = [r for r in records if r['heart_disease'] == 1]
    neg_records = [r for r in records if r['heart_disease'] == 0]

    random.shuffle(pos_records)
    random.shuffle(neg_records)

    n_test_pos = int(len(pos_records) * 0.2)
    n_test_neg = int(len(neg_records) * 0.2)

    test_records = pos_records[:n_test_pos] + neg_records[:n_test_neg]
    train_records = pos_records[n_test_pos:] + neg_records[n_test_neg:]
    random.shuffle(test_records)
    random.shuffle(train_records)

    print(f"Training samples: {len(train_records)} | Testing samples: {len(test_records)}")

    scaler = compute_scaler(train_records, feature_names)

    X_train = [scale_features(r, scaler, feature_names) for r in train_records]
    y_train = [r['heart_disease'] for r in train_records]

    X_test = [scale_features(r, scaler, feature_names) for r in test_records]
    y_test = [r['heart_disease'] for r in test_records]

    models_factory = {
        "Random Forest": lambda: RandomForestPure(n_trees=35, max_depth=5),
        "Logistic Regression": lambda: LogisticRegressionPure(lr=0.04, epochs=1000, l2_reg=0.01),
        "Gaussian Naive Bayes": lambda: GaussianNBPure(),
        "K-Nearest Neighbors (k=7)": lambda: KNNPure(k=7),
        "Decision Tree": lambda: DecisionTreePure(max_depth=4)
    }

    results = {}
    best_model_name = None
    best_score = -1.0

    print("\n--- Model Benchmark Results (5-Fold Stratified Cross-Validation + Holdout Test) ---")
    
    # Pre-generate 5 stratified folds for CV on train set
    cv_folds = stratified_k_folds(train_records, k=5)

    for name, factory in models_factory.items():
        cv_accs = []
        cv_f1s = []
        cv_aucs = []

        for fold_idx in range(5):
            val_records = cv_folds[fold_idx]
            tr_records = [r for idx, f in enumerate(cv_folds) if idx != fold_idx for r in f]

            f_scaler = compute_scaler(tr_records, feature_names)
            f_X_train = [scale_features(r, f_scaler, feature_names) for r in tr_records]
            f_y_train = [r['heart_disease'] for r in tr_records]

            f_X_val = [scale_features(r, f_scaler, feature_names) for r in val_records]
            f_y_val = [r['heart_disease'] for r in val_records]

            m = factory()
            m.fit(f_X_train, f_y_train)
            p_val = m.predict(f_X_val)
            prob_val = m.predict_proba(f_X_val)
            eval_f = evaluate(f_y_val, p_val, prob_val)
            cv_accs.append(eval_f['accuracy'])
            cv_f1s.append(eval_f['f1'])
            cv_aucs.append(eval_f['roc_auc'])

        # Train on full train set
        clf = factory()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)

        metrics = evaluate(y_test, y_pred, y_prob)
        metrics['cv_accuracy_mean'] = round(sum(cv_accs) / len(cv_accs), 4)
        metrics['cv_f1_mean'] = round(sum(cv_f1s) / len(cv_f1s), 4)
        metrics['cv_auc_mean'] = round(sum(cv_aucs) / len(cv_aucs), 4)
        results[name] = metrics

        print(f"[{name:25}] Test Acc: {metrics['accuracy']*100:.2f}% | F1: {metrics['f1']:.4f} | Recall: {metrics['recall']*100:.2f}% | ROC-AUC: {metrics['roc_auc']:.4f} | CV Acc: {metrics['cv_accuracy_mean']*100:.2f}%")

        combined = 0.5 * metrics['f1'] + 0.5 * metrics['accuracy']
        if combined > best_score:
            best_score = combined
            best_model_name = name

    print(f"\n>>> Best Selected Model: {best_model_name} (Combined F1+Acc Score: {best_score:.4f})")

    # Retrain on ALL records for final production pipeline
    full_scaler = compute_scaler(records, feature_names)
    X_full = [scale_features(r, full_scaler, feature_names) for r in records]
    y_full = [r['heart_disease'] for r in records]

    final_model = models_factory[best_model_name]()
    final_model.fit(X_full, y_full)

    # Feature importances based on Logistic Regression coefficients & correlation
    log_reg = LogisticRegressionPure(lr=0.04, epochs=1200, l2_reg=0.01)
    log_reg.fit(X_full, y_full)

    feature_importances = {}
    for f, w in zip(feature_names, log_reg.weights):
        feature_importances[f] = round(abs(w), 4)

    trained_artifacts = {
        'best_model': best_model_name,
        'scaler': full_scaler,
        'feature_names': feature_names,
        'logistic_regression_weights': log_reg.weights,
        'logistic_regression_bias': log_reg.bias,
        'feature_importances': feature_importances,
        'metrics': results,
        'dataset_summary': {
            'total_samples': len(records),
            'positive_cases': pos_count,
            'negative_cases': len(records) - pos_count,
            'prevalence_pct': round(pos_count / len(records) * 100, 2)
        }
    }

    with open(os.path.join(model_dir, "model_artifacts.json"), "w") as f:
        json.dump(trained_artifacts, f, indent=2)

    print(f"Model artifacts successfully saved to {os.path.join(model_dir, 'model_artifacts.json')}!")

if __name__ == "__main__":
    main()
