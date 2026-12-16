from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd
import z3
from sklearn.tree import DecisionTreeClassifier

TARGET_NAME = "loan_status"


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    threshold: float  # só para exibir, a fórmula usa o corte real
    formula: z3.BoolRef

    def __str__(self) -> str:
        return f"{self.feature} {self.op} {self.threshold:.6g}"


@dataclass(frozen=True)
class Path:
    leaf: int
    conditions: tuple[Condition, ...]
    label: int
    antecedent: z3.BoolRef
    formula: z3.BoolRef

    def __str__(self) -> str:
        antecedent = " ∧ ".join(f"({c})" for c in self.conditions)
        return f"{antecedent} → ({TARGET_NAME} = {self.label})"


@dataclass(frozen=True)
class TreeFormulas:
    variables: dict[str, z3.ArithRef]
    target: z3.ArithRef
    paths: tuple[Path, ...]

    @property
    def formulas(self) -> list[z3.BoolRef]:
        return [p.formula for p in self.paths]


def _rational(value: float) -> z3.RatNumRef:
    fraction = Fraction(float(value))
    return z3.RatVal(fraction.numerator, fraction.denominator)


def _float32_boundary(threshold: float) -> tuple[Fraction, bool]:
    """O sklearn arredonda x para float32 antes de comparar com o limiar, então o corte
    real da árvore não fica no limiar, e sim num ponto m bem próximo. É esse m que o Z3 usa.
    Exatamente em m o arredondamento empata entre os dois lados. O segundo valor
    retornado diz se, nesse empate, x vai para a esquerda."""
    below = np.float32(threshold)
    if float(below) > threshold:
        below = np.nextafter(below, np.float32(-np.inf))
    above = np.nextafter(below, np.float32(np.inf))
    m = (Fraction(float(below)) + Fraction(float(above))) / 2
    m_goes_left = int(below.view(np.uint32)) & 1 == 0
    return m, m_goes_left


def tree_to_z3(clf: DecisionTreeClassifier) -> TreeFormulas:
    feature_names = list(clf.feature_names_in_)
    variables = {name: z3.Real(name) for name in feature_names}
    target = z3.Int(TARGET_NAME)
    tree = clf.tree_
    paths: list[Path] = []

    def visit(node: int, conditions: list[Condition]) -> None:
        if tree.children_left[node] == -1:
            label = int(clf.classes_[np.argmax(tree.value[node][0])])
            antecedent = z3.And([c.formula for c in conditions])
            paths.append(Path(node, tuple(conditions), label, antecedent, z3.Implies(antecedent, target == label)))
            return

        name = feature_names[tree.feature[node]]
        x = variables[name]
        threshold = float(tree.threshold[node])
        m, m_goes_left = _float32_boundary(threshold)
        m = z3.RatVal(m.numerator, m.denominator)
        left, right = (x <= m, x > m) if m_goes_left else (x < m, x >= m)

        visit(tree.children_left[node], conditions + [Condition(name, "<=", threshold, left)])
        visit(tree.children_right[node], conditions + [Condition(name, ">", threshold, right)])

    visit(0, [])
    return TreeFormulas(variables, target, tuple(paths))


def _is_sat(*formulas: z3.BoolRef) -> bool:
    solver = z3.Solver()
    solver.add(*formulas)
    return solver.check() == z3.sat


def check_structure(tree_formulas: TreeFormulas) -> dict[str, bool]:
    """Se os caminhos cobrem tudo e não se sobrepõem, cada entrada cai em exatamente uma folha."""
    antecedents = [p.antecedent for p in tree_formulas.paths]
    return {
        "exaustivo": not _is_sat(z3.Not(z3.Or(antecedents))),
        "mutuamente_exclusivo": not _is_sat(z3.AtLeast(*antecedents, 2)),
        "sem_caminhos_vazios": all(_is_sat(a) for a in antecedents),
    }


def check_fidelity(tree_formulas: TreeFormulas, clf: DecisionTreeClassifier, X: pd.DataFrame) -> dict:
    solver = z3.Solver()
    solver.add(*tree_formulas.formulas)
    variables = [tree_formulas.variables[name] for name in X.columns]

    expected = clf.predict(X)
    mismatches = []
    for i, row in enumerate(X.itertuples(index=False)):
        solver.push()
        solver.add(*(v == _rational(value) for v, value in zip(variables, row)))
        deduced = solver.model().eval(tree_formulas.target).as_long() if solver.check() == z3.sat else None
        solver.pop()
        if deduced != int(expected[i]):
            mismatches.append({"linha": X.index[i], "z3": deduced, "arvore": int(expected[i])})

    return {"total": len(X), "divergencias": mismatches}


def boundary_points(clf: DecisionTreeClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """Pontos em cima dos limiares e logo ao lado. O dataset quase nunca cai ali,
    mas o usuário pode informar um valor que cai, como uma taxa de 14,04%."""
    tree = clf.tree_
    X = X.astype(float)
    reaches = clf.decision_path(X).tocsc()
    rows = []
    for node in np.flatnonzero(tree.children_left != -1):
        rows_at_node = reaches[:, node].indices
        if len(rows_at_node) == 0:
            continue
        threshold = float(tree.threshold[node])
        m = float(_float32_boundary(threshold)[0])
        candidates = {threshold, m}
        candidates |= {np.nextafter(v, direction) for v in (threshold, m) for direction in (-np.inf, np.inf)}
        feature = X.columns[tree.feature[node]]
        for value in sorted(candidates):
            row = X.iloc[rows_at_node[0]].copy()
            row[feature] = value
            rows.append(row)
    return pd.DataFrame(rows, columns=X.columns).reset_index(drop=True)


if __name__ == "__main__":
    from pathlib import Path as FilePath
    import sys

    if not __package__:
        _SRC_DIR = str(FilePath(__file__).resolve().parent.parent)
        if _SRC_DIR not in sys.path:
            sys.path.insert(0, _SRC_DIR)

    from core.decision_tree import MODEL_PATH, load_data, load_model, save_model, train

    if MODEL_PATH.exists():
        clf = load_model()
    else:
        clf, _, _ = train()
        save_model(clf)

    tree_formulas = tree_to_z3(clf)
    print(f"{len(tree_formulas.paths)} caminhos extraídos:\n")
    for i, path in enumerate(tree_formulas.paths, start=1):
        print(f"Caminho {i:>2} (folha {path.leaf}): {path}")

    print("\nEstrutura:", check_structure(tree_formulas))

    X, _ = load_data()
    for name, data in (("dataset completo", X), ("pontos de fronteira", boundary_points(clf, X))):
        fidelity = check_fidelity(tree_formulas, clf, data)
        n_ok = fidelity["total"] - len(fidelity["divergencias"])
        print(f"Fidelidade ({name}): {n_ok}/{fidelity['total']} iguais a clf.predict")
        for mismatch in fidelity["divergencias"][:5]:
            print("  divergência:", mismatch)
