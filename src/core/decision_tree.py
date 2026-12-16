from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "credit_risk_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "decision_tree.joblib"
TARGET_COLUMN = "loan_status"
RANDOM_STATE = 42
DEFAULT_MAX_DEPTH = 9
DEFAULT_CCP_ALPHA = 0.0002


def load_data(dataset_path: Path = DATASET_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(dataset_path).dropna()

    df = df[
        (df["person_age"] <= 117)
        & (df["person_emp_length"] < df["person_age"])
        & (df["person_income"] > 0)
    ]

    y = df[TARGET_COLUMN].astype(int)
    X = df.drop(columns=[TARGET_COLUMN]).copy()

    # Recalcula para valer exatamente loan_amnt / person_income, relação que o Z3 impõe (seção 5).
    # No CSV a coluna vem arredondada (2 casas) e várias linhas divergem além de um arredondamento de até 0,09.
    # Sem recalcular, a árvore aprenderia com pontos que o Z3 rejeitaria.
    X["loan_percent_income"] = X["loan_amnt"] / X["person_income"]
    X["cb_person_default_on_file"] = (X["cb_person_default_on_file"] == "Y").astype(int)

    X = pd.get_dummies(X, columns=["person_home_ownership"], prefix="PHO", dtype=int)
    X = pd.get_dummies(X, columns=["loan_intent"], prefix="LI", dtype=int)
    X = pd.get_dummies(X, columns=["loan_grade"], prefix="LG", dtype=int)

    return X, y


def train(
    dataset_path: Path = DATASET_PATH,
    max_depth: int = DEFAULT_MAX_DEPTH,
    ccp_alpha: float = DEFAULT_CCP_ALPHA,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[DecisionTreeClassifier, pd.DataFrame, pd.Series]:
    X, y = load_data(dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        ccp_alpha=ccp_alpha,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)

    return clf, X_test, y_test


def save_model(clf: DecisionTreeClassifier, model_path: Path = MODEL_PATH) -> Path:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    return model_path


def load_model(model_path: Path = MODEL_PATH) -> DecisionTreeClassifier:
    return joblib.load(model_path)


def evaluate(
    clf: DecisionTreeClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred),
    }


if __name__ == "__main__":
    clf, X_test, y_test = train()
    metrics = evaluate(clf, X_test, y_test)
    saved_path = save_model(clf)

    print(
        f"Árvore treinada: profundidade={clf.get_depth()}, "
        f"folhas={clf.get_n_leaves()}, features={clf.n_features_in_}"
    )
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1       : {metrics['f1']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"Matriz de confusão: {metrics['confusion_matrix']}")
    print("\nRelatório de classificação:\n" + metrics["classification_report"])
    print(f"Modelo salvo em: {saved_path}")
