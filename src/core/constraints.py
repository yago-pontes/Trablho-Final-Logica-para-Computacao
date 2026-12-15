from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import sys

if not __package__:
    _SRC_DIR = str(Path(__file__).resolve().parent.parent)
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)

import pandas as pd
import z3

from core.tree_to_z3 import _rational

NUMERIC_FEATURES = {
    "person_age": "idade",
    "person_income": "renda anual",
    "person_emp_length": "tempo de emprego",
    "loan_amnt": "valor do empréstimo",
    "loan_int_rate": "taxa de juros",
    "cb_person_cred_hist_length": "tempo de histórico de crédito",
}
ONE_HOT_GROUPS = {
    "PHO_": "moradia",
    "LI_": "finalidade do empréstimo",
    "LG_": "classificação de crédito",
}
MIN_WORKING_AGE = 14
MIN_CREDIT_AGE = 16


@dataclass(frozen=True)
class Constraint:
    description: str
    formula: z3.BoolRef


def dataset_bounds(X: pd.DataFrame) -> dict[str, tuple[Fraction, Fraction]]:
    bounds = {
        name: (Fraction(float(X[name].min())), Fraction(float(X[name].max())))
        for name in NUMERIC_FEATURES
    }
    ratios = [
        Fraction(float(amount)) / Fraction(float(income))
        for amount, income in zip(X["loan_amnt"], X["person_income"])
    ]
    bounds["loan_percent_income"] = (min(ratios), max(ratios))
    return bounds


def _z3(value: Fraction) -> z3.RatNumRef:
    return z3.RatVal(value.numerator, value.denominator)


def _format(value: float) -> str:
    if value.is_integer():
        return f"{int(value):,}".replace(",", ".")
    return f"{value:.2f}".replace(".", ",")


def _percent(value: Fraction) -> str:
    return _format(round(float(value) * 100, 2)) + "%"


def _one_hot_constraint(
    variables: dict[str, z3.ArithRef],
    prefix: str,
    label: str,
) -> Constraint:
    categories = []
    group = []
    rules = []
    for name in sorted(variables):
        if name.startswith(prefix):
            var = variables[name]
            categories.append(name.removeprefix(prefix))
            group.append(var)
            rules.append(z3.Or(var == 0, var == 1))

    rules.append(z3.Sum(group) == 1)
    description = f"{label} deve ser exatamente uma entre {', '.join(categories)}"
    return Constraint(description, z3.And(rules))


def domain_constraints(
    variables: dict[str, z3.ArithRef],
    bounds: dict[str, tuple[Fraction, Fraction]],
) -> list[Constraint]:
    v = variables
    constraints = []

    for name, label in NUMERIC_FEATURES.items():
        low, high = bounds[name]
        constraints.append(Constraint(
            f"{label} deve estar entre {_format(float(low))} e {_format(float(high))}",
            z3.And(v[name] >= _z3(low), v[name] <= _z3(high)),
        ))

    constraints.append(Constraint(
        f"tempo de emprego não pode indicar início de trabalho antes dos {MIN_WORKING_AGE} anos",
        v["person_age"] - v["person_emp_length"] >= MIN_WORKING_AGE,
    ))

    constraints.append(Constraint(
        f"tempo de histórico de crédito não pode indicar primeiro crédito antes dos {MIN_CREDIT_AGE} anos",
        v["person_age"] - v["cb_person_cred_hist_length"] >= MIN_CREDIT_AGE,
    ))

    for prefix, label in ONE_HOT_GROUPS.items():
        constraints.append(_one_hot_constraint(v, prefix, label))

    default = v["cb_person_default_on_file"]
    constraints.append(Constraint(
        "histórico de inadimplência deve ser sim ou não",
        z3.Or(default == 0, default == 1),
    ))

    constraints.append(Constraint(
        "proporção do empréstimo na renda deve ser igual a valor do empréstimo ÷ renda anual",
        v["loan_percent_income"] * v["person_income"] == v["loan_amnt"],
    ))

    max_ratio = bounds["loan_percent_income"][1]
    constraints.append(Constraint(
        f"valor do empréstimo deve ser de no máximo {_percent(max_ratio)} da renda anual",
        v["loan_amnt"] <= _z3(max_ratio) * v["person_income"],
    ))
    return constraints


if __name__ == "__main__":
    from core.decision_tree import MODEL_PATH, load_data, load_model, save_model, train
    from core.tree_to_z3 import tree_to_z3

    if MODEL_PATH.exists():
        clf = load_model()
    else:
        clf, _, _ = train()
        save_model(clf)

    X, _ = load_data()
    v = tree_to_z3(clf).variables
    constraints = domain_constraints(v, dataset_bounds(X))
    print(f"{len(constraints)} restrições:")
    for c in constraints:
        print("  -", c.description)

    solver = z3.Solver()
    solver.add(*(c.formula for c in constraints))
    columns = [name for name in X.columns if name != "loan_percent_income"]
    rejected = []
    for index, row in zip(X.index, X[columns].itertuples(index=False)):
        solver.push()
        solver.add(*(v[name] == _rational(value) for name, value in zip(columns, row)))
        if solver.check() != z3.sat:
            rejected.append(index)
        solver.pop()
    print(f"\nLinhas do dataset aceitas: {len(X) - len(rejected)}/{len(X)}")
    for index in rejected[:5]:
        print("  rejeitada:", index)

    invalid_cases = {
        "idade": {"person_age": 200},
        "renda anual": {"person_income": -1000},
        "tempo de emprego não pode indicar": {"person_age": 20, "person_emp_length": 7},
        "tempo de histórico de crédito não pode indicar": {"person_age": 20, "cb_person_cred_hist_length": 5},
        "moradia": {"PHO_RENT": 1, "PHO_OWN": 1},
        "histórico de inadimplência": {"cb_person_default_on_file": 0.5},
        "proporção": {"person_income": 60000, "loan_amnt": 15000, "loan_percent_income": 0.5},
        "valor do empréstimo deve ser de no máximo": {"person_income": 20000, "loan_amnt": 35000},
    }
    print("\nEntradas inválidas:")
    for expected, facts in invalid_cases.items():
        solver = z3.Solver()
        for c in constraints:
            solver.assert_and_track(c.formula, c.description)
        solver.add(*(v[name] == _rational(value) for name, value in facts.items()))
        result = solver.check()
        core = [str(label) for label in solver.unsat_core()] if result == z3.unsat else []
        ok = any(label.startswith(expected) for label in core)
        print(f"  {'ok' if ok else 'FALHOU'}  {facts} -> {result}, core: {core}")
