from fractions import Fraction
import operator
from pathlib import Path
import sys

if not __package__:
    _SRC_DIR = str(Path(__file__).resolve().parent.parent)
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)

import pandas as pd
import z3
from sklearn.tree import DecisionTreeClassifier

from core.constraints import NUMERIC_FEATURES, ONE_HOT_GROUPS, Constraint, dataset_bounds, domain_constraints
from core.tree_to_z3 import Condition, TreeFormulas, _rational, tree_to_z3

APPROVED, DENIED = 0, 1
SOLVER_TIMEOUT_MS = 10_000
FACT_PREFIX = "informado: "
DERIVED = "loan_percent_income"

ONE_HOT_ATTRIBUTES = {"PHO_": "person_home_ownership", "LI_": "loan_intent", "LG_": "loan_grade"}
PREFIX_OF = {attribute: prefix for prefix, attribute in ONE_HOT_ATTRIBUTES.items()}
ATTRIBUTE_ORDER = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_percent_income", "loan_int_rate",
    "cb_person_default_on_file", "cb_person_cred_hist_length",
]
LABELS = {**NUMERIC_FEATURES, DERIVED: "proporção do empréstimo na renda"}

IMMUTABLE = {"person_age", "cb_person_default_on_file", "cb_person_cred_hist_length", "loan_grade"}
INCREASE_ONLY = {"person_income", "person_emp_length"}
INTEGER_ATTRIBUTES = {"person_income", "loan_amnt", "person_emp_length"}
CENTS_ATTRIBUTES = {"loan_int_rate"}

_Z3_COMPARE_OPS = {
    z3.Z3_OP_LE: operator.le,
    z3.Z3_OP_LT: operator.lt,
    z3.Z3_OP_GE: operator.ge,
    z3.Z3_OP_GT: operator.gt,
}


def attribute_of(column: str) -> str:
    for prefix, attribute in ONE_HOT_ATTRIBUTES.items():
        if column.startswith(prefix):
            return attribute
    return column


def _number(value: z3.ExprRef) -> int | float:
    q = value.as_fraction()
    return int(q) if q.denominator == 1 else round(float(q), 2)


def _br(value: float) -> str:
    text = f"{value:,.2f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def _format_threshold(feature: str, value: float) -> str:
    if feature == DERIVED:
        return _br(value * 100) + "%"
    if feature == "loan_int_rate":
        return _br(value) + "%"
    return _br(value)


def describe_conditions(conditions: tuple[Condition, ...]) -> list[str]:
    lower: dict[str, float] = {}
    upper: dict[str, float] = {}
    chosen: dict[str, set[str]] = {}
    excluded: dict[str, set[str]] = {}
    default = None

    for c in conditions:
        attribute = attribute_of(c.feature)
        if attribute in PREFIX_OF:
            prefix = PREFIX_OF[attribute]
            category = c.feature.removeprefix(prefix)
            if c.op == ">":
                chosen.setdefault(prefix, set()).add(category)
            else:
                excluded.setdefault(prefix, set()).add(category)
        elif c.feature == "cb_person_default_on_file":
            default = c.op == ">"
        elif c.op == ">":
            lower[c.feature] = max(lower[c.feature], c.threshold) if c.feature in lower else c.threshold
        else:
            upper[c.feature] = min(upper[c.feature], c.threshold) if c.feature in upper else c.threshold

    parts: dict[str, str] = {}
    for feature in set(lower) | set(upper):
        label = LABELS[feature]
        low, high = lower.get(feature), upper.get(feature)
        if low is not None and high is not None:
            parts[feature] = (
                f"{label} acima de {_format_threshold(feature, low)} "
                f"e até {_format_threshold(feature, high)}"
            )
        elif low is not None:
            parts[feature] = f"{label} acima de {_format_threshold(feature, low)}"
        else:
            parts[feature] = f"{label} até {_format_threshold(feature, high)}"

    for prefix in set(chosen) | set(excluded):
        label = ONE_HOT_GROUPS[prefix]
        if prefix in chosen:
            text = f"{label} é {', '.join(sorted(chosen[prefix]))}"
        else:
            text = f"{label} não é {' nem '.join(sorted(excluded[prefix]))}"
        parts[ONE_HOT_ATTRIBUTES[prefix]] = text

    if default is not None:
        parts["cb_person_default_on_file"] = ("com" if default else "sem") + " inadimplência anterior registrada"
    return [parts[a] for a in ATTRIBUTE_ORDER if a in parts]


class CreditAnalysis:
    def __init__(self, tree_formulas: TreeFormulas, constraints: list[Constraint]):
        self.tree = tree_formulas
        self.constraints = constraints
        v = tree_formulas.variables
        ratio_eq = v[DERIVED] * v["person_income"] == v["loan_amnt"]
        matches = [c for c in constraints if c.formula.eq(ratio_eq)]
        if len(matches) != 1:
            raise ValueError(f"Esperava exatamente uma restrição {ratio_eq}, encontrei {len(matches)}")
        self.ratio_constraint = matches[0]

    @classmethod
    def from_model(cls, clf: DecisionTreeClassifier, X: pd.DataFrame) -> "CreditAnalysis":
        tree_formulas = tree_to_z3(clf)
        return cls(tree_formulas, domain_constraints(tree_formulas.variables, dataset_bounds(X)))

    def _solver(self, facts: dict[str, float]) -> z3.Solver:
        unknown = set(facts) - set(self.tree.variables)
        if unknown:
            raise ValueError(f"Atributos desconhecidos: {sorted(unknown)}")

        solver = z3.Solver()
        solver.set(timeout=SOLVER_TIMEOUT_MS)
        solver.add(*self.tree.formulas)
        for constraint in self.constraints:
            solver.assert_and_track(constraint.formula, constraint.description)
        v = self.tree.variables
        for name, value in facts.items():
            solver.assert_and_track(v[name] == _rational(value), f"{FACT_PREFIX}{name} = {value}")
        return solver

    def _linearize_condition(self, condition: Condition) -> z3.BoolRef:
        """Troca (loan_percent_income OP m) por (loan_amnt OP m * person_income).

        Como person_income > 0 no domínio, a desigualdade é equivalente e evita
        multiplicação entre variáveis no z3.Optimize.
        """
        if condition.feature != DERIVED:
            return condition.formula
        v = self.tree.variables
        pct, amount, income = v[DERIVED], v["loan_amnt"], v["person_income"]
        op = _Z3_COMPARE_OPS[condition.formula.decl().kind()]
        lhs, rhs = condition.formula.arg(0), condition.formula.arg(1)
        if lhs.eq(pct):
            return op(amount, rhs * income)
        if rhs.eq(pct):
            return op(lhs * income, amount)
        raise ValueError(f"Condição inesperada para {DERIVED}: {condition.formula}")

    def _formulas(self, fixed: dict[str, float]) -> list[z3.BoolRef]:
        """Árvore linearizada + restrições de domínio com atributos fixos substituídos.

        A restrição da proporção fica de fora: as condições da árvore sobre a proporção já
        foram reescritas em termos de valor e renda, então ela não é mais necessária.
        """
        v = self.tree.variables
        tree_formulas = [
            z3.Implies(z3.And([self._linearize_condition(c) for c in path.conditions]), self.tree.target == path.label)
            for path in self.tree.paths
        ]
        constraints = [c.formula for c in self.constraints if c is not self.ratio_constraint]
        formulas = [*tree_formulas, *constraints]

        if not fixed:
            return formulas
        pairs = [(v[name], _rational(value)) for name, value in fixed.items()]
        return [z3.simplify(z3.substitute(f, *pairs)) for f in formulas]

    def _invalid(self, solver: z3.Solver, facts: dict[str, float]) -> dict:
        core = [str(label) for label in solver.unsat_core()]
        result = {
            "status": "invalido",
            "restricoes_violadas": [label for label in core if not label.startswith(FACT_PREFIX)],
            "valores_em_conflito": [
                label.removeprefix(FACT_PREFIX) for label in core if label.startswith(FACT_PREFIX)
            ],
        }
        income = float(facts.get("person_income", 0))
        if self.ratio_constraint.description in core and "loan_amnt" in facts and income > 0:
            result["proporcao_calculada"] = round(float(facts["loan_amnt"]) / income, 4)
        return result

    def _validate(self, facts: dict[str, float]) -> tuple[dict | None, z3.Solver]:
        solver = self._solver(facts)
        status = solver.check()
        if status == z3.unsat:
            return self._invalid(solver, facts), solver
        if status == z3.unknown:
            return {"status": "desconhecido"}, solver
        return None, solver

    def _tree_attributes(self) -> set[str]:
        used = {attribute_of(c.feature) for p in self.tree.paths for c in p.conditions}
        if DERIVED in used:
            used |= {"person_income", "loan_amnt"}
        used.discard(DERIVED)
        return used

    def _informed_attributes(self, facts: dict[str, float]) -> set[str]:
        informed = {attribute_of(name) for name in facts if attribute_of(name) not in PREFIX_OF}
        for prefix, attribute in ONE_HOT_ATTRIBUTES.items():
            columns = [name for name in self.tree.variables if name.startswith(prefix)]
            present = [c for c in columns if c in facts]
            if any(facts[c] == 1 for c in present) or len(present) >= len(columns) - 1:
                informed.add(attribute)
        if DERIVED in informed:
            if "person_income" in informed:
                informed.add("loan_amnt")
            elif "loan_amnt" in informed:
                informed.add("person_income")
        return informed

    def _missing(self, facts: dict[str, float], needed: set[str]) -> list[str]:
        informed = self._informed_attributes(facts)
        return [a for a in ATTRIBUTE_ORDER if a in needed and a not in informed]

    def missing_attributes(self, solver: z3.Solver, facts: dict[str, float]) -> list[str]:
        needed = set()
        for path in self.tree.paths:
            if solver.check(path.antecedent) != z3.unsat:
                needed.update(attribute_of(c.feature) for c in path.conditions)
        if DERIVED in needed and DERIVED not in facts:
            needed |= {"person_income", "loan_amnt"}
        needed.discard(DERIVED)
        return self._missing(facts, needed)

    def _value(self, attribute: str, value_of) -> float | str | None:
        if attribute in PREFIX_OF:
            prefix = PREFIX_OF[attribute]
            columns = sorted(name for name in self.tree.variables if name.startswith(prefix))
            return next((c.removeprefix(prefix) for c in columns if value_of(c) == 1), None)
        return value_of(attribute)

    @staticmethod
    def _resolve_derived(facts: dict[str, float]) -> dict[str, float]:
        resolved = dict(facts)
        if DERIVED not in resolved:
            return resolved
        ratio = Fraction(float(resolved.pop(DERIVED)))
        if "loan_amnt" not in resolved and "person_income" in resolved:
            resolved["loan_amnt"] = float(ratio * Fraction(float(resolved["person_income"])))
        elif "person_income" not in resolved and "loan_amnt" in resolved and ratio:
            resolved["person_income"] = float(Fraction(float(resolved["loan_amnt"])) / ratio)
        return resolved

    def _extract_changes(
        self,
        model: z3.ModelRef,
        original: dict[str, float],
        changed: dict[str, z3.BoolRef],
    ) -> dict[str, dict]:
        v = self.tree.variables

        def from_model(name: str) -> int | float:
            return _number(model.eval(v[name], model_completion=True))

        def from_original(name: str) -> float:
            return original.get(name, 0)

        return {
            attribute: {
                "de": self._value(attribute, from_original),
                "para": self._value(attribute, from_model),
            }
            for attribute in ATTRIBUTE_ORDER
            if attribute in changed and z3.is_true(model.eval(changed[attribute], model_completion=True))
        }

    def _classify(self, facts: dict[str, float]) -> tuple[dict, z3.Solver]:
        error, solver = self._validate(facts)
        if error:
            return error, solver

        possible = []
        for label in (APPROVED, DENIED):
            status = solver.check(self.tree.target == label)
            if status == z3.unknown:
                return {"status": "desconhecido"}, solver
            if status == z3.sat:
                possible.append(label)

        if possible == [APPROVED]:
            return {"status": "aprovado", "loan_status": APPROVED}, solver
        if possible == [DENIED]:
            return {"status": "negado", "loan_status": DENIED}, solver

        return {"status": "indeterminado", "perguntar": self.missing_attributes(solver, facts)}, solver

    def classify(self, facts: dict[str, float]) -> dict:
        """Aprovado ou negado só quando a outra classe é impossível (unsat)."""
        return self._classify(facts)[0]

    def explain(self, facts: dict[str, float]) -> dict:
        """Caminhos da árvore compatíveis com os fatos que levam à decisão."""
        result, solver = self._classify(facts)
        if result["status"] not in ("aprovado", "negado"):
            return result
        reasons = []
        for path in self.tree.paths:
            if path.label != result["loan_status"]:
                continue
            status = solver.check(path.antecedent)
            if status == z3.unknown:
                return {"status": "desconhecido"}
            if status == z3.sat:
                reasons.append(describe_conditions(path.conditions))
        return {**result, "motivos": reasons}

    def counterfactual(self, facts: dict[str, float]) -> dict:
        """Menor conjunto de alterações viáveis que leva à aprovação.

        Minimiza primeiro quantos atributos mudam e depois o quanto mudam. Exige todos os
        atributos usados pela árvore: um atributo livre receberia do Z3 o valor mais
        favorável, e a sugestão sairia otimista demais.
        """
        result, _ = self._classify(facts)
        if result["status"] != "negado":
            return result
        missing = self._missing(facts, self._tree_attributes())
        if missing:
            return {"status": "faltam_dados", "perguntar": missing}

        work_facts = self._resolve_derived(facts)
        groups: dict[str, dict[str, float]] = {}
        for name, value in work_facts.items():
            groups.setdefault(attribute_of(name), {})[name] = value

        fixed = {
            name: value
            for attribute, columns in groups.items() if attribute in IMMUTABLE
            for name, value in columns.items()
        }

        optimizer = z3.Optimize()
        optimizer.set(timeout=SOLVER_TIMEOUT_MS)
        optimizer.add(*self._formulas(fixed), self.tree.target == APPROVED)

        v = self.tree.variables
        changed: dict[str, z3.BoolRef] = {}
        distances = []
        for attribute, columns in groups.items():
            if attribute in IMMUTABLE:
                continue
            same = z3.And([v[name] == _rational(value) for name, value in columns.items()])
            changed[attribute] = z3.Not(same)
            if attribute in PREFIX_OF:
                distances.append(z3.If(changed[attribute], 1, 0))
                continue

            x = v[attribute]
            current = Fraction(float(columns[attribute]))
            current_z3 = z3.RatVal(current.numerator, current.denominator)
            scale = 1 / abs(current) if current else Fraction(1)
            deviation = z3.If(x >= current_z3, x - current_z3, current_z3 - x)
            distances.append(deviation * z3.RatVal(scale.numerator, scale.denominator))

            if attribute in INTEGER_ATTRIBUTES:
                optimizer.add(z3.Or(same, z3.IsInt(x)))
            elif attribute in CENTS_ATTRIBUTES:
                optimizer.add(z3.Or(same, z3.IsInt(x * 100)))
            if attribute in INCREASE_ONLY:
                optimizer.add(x >= current_z3)

        if not changed:
            return {"status": "sem_alternativa", "fixos": sorted(a for a in groups if a in IMMUTABLE)}
        optimizer.minimize(z3.Sum([z3.If(c, 1, 0) for c in changed.values()]))
        if distances:
            optimizer.minimize(z3.Sum(distances))

        status = optimizer.check()
        if status == z3.unsat:
            return {"status": "sem_alternativa", "fixos": sorted(a for a in groups if a in IMMUTABLE)}
        if status == z3.unknown:
            return {"status": "desconhecido"}
        return {"status": "alternativa", "alteracoes": self._extract_changes(optimizer.model(), work_facts, changed)}

    def maximize_amount(self, facts: dict[str, float]) -> dict:
        error, _ = self._validate(facts)
        if error:
            return error
        facts = {name: value for name, value in self._resolve_derived(facts).items() if name != "loan_amnt"}
        missing = self._missing(facts, self._tree_attributes() - {"loan_amnt"})
        if missing:
            return {"status": "faltam_dados", "perguntar": missing}

        amount = self.tree.variables["loan_amnt"]
        optimizer = z3.Optimize()
        optimizer.set(timeout=SOLVER_TIMEOUT_MS)
        # Inteiro é escolhido porque as condições da árvore têm limites estritos e, com valor real,
        # o máximo nunca seria atingido.
        optimizer.add(*self._formulas(facts), self.tree.target == APPROVED, z3.IsInt(amount))
        optimizer.maximize(amount)

        status = optimizer.check()
        if status == z3.unsat:
            return {"status": "sem_aprovacao"}
        if status == z3.unknown:
            return {"status": "desconhecido"}

        value = _number(optimizer.model().eval(amount, model_completion=True))
        result = {"status": "maximo", "loan_amnt": value}
        if "person_income" in facts:
            result["loan_percent_income"] = round(value / facts["person_income"], 4)
        return result


if __name__ == "__main__":
    import time

    from core.decision_tree import MODEL_PATH, load_data, load_model, save_model, train

    if MODEL_PATH.exists():
        clf = load_model()
    else:
        clf, _, _ = train()
        save_model(clf)

    X, _ = load_data()
    analysis = CreditAnalysis.from_model(clf, X)

    def predict(row: pd.Series) -> int:
        row = row.copy()
        row["loan_percent_income"] = row["loan_amnt"] / row["person_income"]
        return int(clf.predict(row.to_frame().T.astype(float))[0])

    def apply(row: pd.Series, changes: dict) -> pd.Series:
        row = row.copy()
        for attribute, change in changes.items():
            if attribute in PREFIX_OF:
                prefix = PREFIX_OF[attribute]
                row[[c for c in row.index if c.startswith(prefix)]] = 0
                row[prefix + change["para"]] = 1
            else:
                row[attribute] = change["para"]
        return row

    sample = X.sample(300, random_state=0)
    expected = {APPROVED: "aprovado", DENIED: "negado"}
    mismatches = 0
    for (_, row), prediction in zip(sample.iterrows(), clf.predict(sample)):
        result = analysis.classify(row.drop("loan_percent_income").to_dict())
        mismatches += result["status"] != expected[int(prediction)]
    print(f"classify: {len(sample) - mismatches}/{len(sample)} iguais a clf.predict")

    cenario_a = {
        "person_age": 32, "person_income": 78000, "person_emp_length": 5,
        "loan_amnt": 15000, "LI_PERSONAL": 1, "cb_person_default_on_file": 0,
    }
    cenario_b = {"person_age": 28, "loan_amnt": 20000, "LI_EDUCATION": 1}
    print("\nCenário A:", analysis.classify(cenario_a))
    print("Cenário B:", analysis.classify(cenario_b))
    print("Renda negativa:", analysis.classify({"person_income": -1000}))
    print(
        "Proporção inconsistente:",
        analysis.classify({"person_income": 60000, "loan_amnt": 15000, "loan_percent_income": 0.5}),
    )

    print("\nexplain, Cenário A:")
    for reason in analysis.explain(cenario_a)["motivos"]:
        print("  -", " | ".join(reason))
    denied = sample[clf.predict(sample) == DENIED].head(20)
    first_denied = denied.iloc[0].drop("loan_percent_income").to_dict()
    print("explain, primeira linha negada:")
    for reason in analysis.explain(first_denied)["motivos"]:
        print("  -", " | ".join(reason))

    print(f"\ncounterfactual em {len(denied)} linhas negadas:")
    start, statuses, wrong = time.perf_counter(), {}, []
    for index, row in denied.iterrows():
        result = analysis.counterfactual(row.drop("loan_percent_income").to_dict())
        statuses[result["status"]] = statuses.get(result["status"], 0) + 1
        if result["status"] == "alternativa" and predict(apply(row, result["alteracoes"])) != APPROVED:
            wrong.append(index)
        if index == denied.index[0]:
            print("  exemplo:", result)
    print(f"  status: {statuses}; alternativas reprovadas pela árvore: {wrong}")
    print(f"  {(time.perf_counter() - start) / len(denied):.2f} s por consulta")
    print("  sem dados completos (Cenário B):", analysis.counterfactual(cenario_b))

    cenario_d = {"person_income": 60000, "person_age": 30, "cb_person_default_on_file": 0, "LI_PERSONAL": 1}
    print("\nmaximize, Cenário D:", analysis.maximize_amount(cenario_d))
    completo = {**cenario_d, "PHO_RENT": 1, "person_emp_length": 4, "LG_B": 1,
                "loan_int_rate": 11.0, "cb_person_cred_hist_length": 5}
    result = analysis.maximize_amount(completo)
    print("maximize, Cenário D completo:", result)
    if result["status"] == "maximo":
        row = pd.Series(0.0, index=X.columns)
        for name, value in completo.items():
            row[name] = value
        for amount in (result["loan_amnt"], result["loan_amnt"] + 1):
            row["loan_amnt"] = amount
            print(f"  árvore com loan_amnt = {amount}: {expected[predict(row)]}")
    print(
        "maximize, proporção inconsistente:",
        analysis.maximize_amount({**completo, "loan_amnt": 15000, "loan_percent_income": 0.5}),
    )
