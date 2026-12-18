from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
import re

import ollama

from core.constraints import ONE_HOT_GROUPS
from core.credit_analysis import (
    ATTRIBUTE_ORDER,
    DERIVED,
    LABELS,
    ONE_HOT_ATTRIBUTES,
    PREFIX_OF,
    CreditAnalysis,
    _br,
    attribute_of,
)
from llm.extractor import (
    DEFAULT_MODEL,
    Extraction,
    extract,
    extraction_to_facts,
)

CATEGORY_LABELS = {
    "RENT": "aluguel",
    "OWN": "casa própria",
    "MORTGAGE": "financiada (hipoteca)",
    "OTHER": "outra",
    "PERSONAL": "pessoal",
    "EDUCATION": "educação",
    "MEDICAL": "despesas médicas",
    "VENTURE": "negócios",
    "HOMEIMPROVEMENT": "reforma residencial",
    "DEBTCONSOLIDATION": "consolidação de dívidas",
}
ATTRIBUTE_LABELS = {
    "person_age": "idade",
    "person_income": "renda anual",
    "person_home_ownership": "moradia",
    "person_emp_length": "tempo de emprego",
    "loan_intent": "finalidade do empréstimo",
    "loan_grade": "classificação de crédito",
    "loan_amnt": "valor do empréstimo",
    "loan_percent_income": "proporção do empréstimo na renda anual",
    "loan_int_rate": "taxa de juros",
    "cb_person_default_on_file": "inadimplência anterior",
    "cb_person_cred_hist_length": "tempo de histórico de crédito",
}
ATTRIBUTE_PROMPTS = {
    "person_age": "idade (em anos)",
    "person_income": "renda anual",
    "person_home_ownership": "situação de moradia (aluguel, casa própria, financiada ou outra)",
    "person_emp_length": "tempo de emprego (em anos)",
    "loan_intent": "finalidade do empréstimo (pessoal, educação, médico, negócios, reforma ou consolidação de dívidas)",
    "loan_grade": "classificação de risco do crédito (A a G, se constar em uma proposta)",
    "loan_amnt": "valor do empréstimo",
    "loan_percent_income": "proporção do empréstimo na renda anual",
    "loan_int_rate": "taxa de juros anual do empréstimo (em %)",
    "cb_person_default_on_file": "se já teve histórico de inadimplência (sim ou não)",
    "cb_person_cred_hist_length": "tempo de histórico de crédito (em anos)",
}

_CATEGORY_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) for k in CATEGORY_LABELS) + r")\b")

_CONDITION_PREFIXES: list[tuple[str, str]] = sorted(
    [
        *[(label, attr) for attr, label in LABELS.items()],
        *[(label, ONE_HOT_ATTRIBUTES[prefix]) for prefix, label in ONE_HOT_GROUPS.items()],
    ],
    key=lambda pair: len(pair[0]),
    reverse=True,
)
_YEAR_CONDITION_PREFIXES = ("idade ", "tempo de emprego ", "tempo de histórico de crédito ")

_ACCEPTED_FIELDS = "\n".join(f"- {ATTRIBUTE_PROMPTS[a]}" for a in ATTRIBUTE_ORDER if a != DERIVED)

CHAT_SYSTEM_PROMPT = f"""Você é um analista de crédito de um banco atendendo um cliente em um chat.
ESCOPO ESTRITO: você SÓ pode ajudar com este sistema de análise e simulação de empréstimos:
1) analisar um pedido de empréstimo;
2) explicar o motivo de uma aprovação ou recusa;
3) sugerir o que alterar para conseguir aprovação caso o pedido seja negado;
4) calcular o maior valor de empréstimo que pode ser aprovado;
5) esclarecer quais dados são necessários para a análise.

DADOS ACEITOS PELO SISTEMA (e SOMENTE estes):
{_ACCEPTED_FIELDS}
(Para calcular o limite máximo, o valor do empréstimo não precisa ser informado.)

REGRAS:
- Se o cliente cumprimentar ou perguntar o que você faz, apresente brevemente essas opções em tom cordial.
- Se o cliente perguntar quais dados são necessários ou quiser iniciar uma simulação, liste TODOS os itens da lista "DADOS ACEITOS PELO SISTEMA" (e APENAS estes), deixando claro que ele pode começar informando os dados que tiver.
- NUNCA peça nem mencione dados fora dessa lista (como prazo/tempo de pagamento em meses, parcelas, CPF, score, garantias ou documentos).
- REGRA INVIOLÁVEL DE RECUSA: para QUALQUER pedido fora desse escopo (programação/código, assuntos gerais, política, investimentos, conselhos financeiros genéricos, cálculos soltos etc.), NUNCA execute o pedido e NUNCA escreva código. Recuse educadamente em 1 ou 2 frases dizendo que você atende apenas análises e simulações de empréstimo deste sistema e pergunte se ele deseja iniciar uma simulação.
  Exemplo: se o cliente pedir "Me ajude a escrever um código em Python", responda apenas: "Desculpe, eu atendo apenas análises e simulações de empréstimo deste sistema e não posso ajudar com programação. Gostaria de iniciar uma simulação de empréstimo?"
- Nunca faça avaliações de crédito nem invente regras ou números sem os dados do cliente."""

ANALYSIS_SYSTEM_PROMPT = """Você é um analista de crédito de um banco atendendo um cliente em um chat.
Responda em português brasileiro natural, cordial, claro e direto, usando EXCLUSIVAMENTE os fatos do bloco "DADOS DA ANÁLISE".

ESTILO DE ATENDIMENTO:
- Escreva em APENAS 1 parágrafo curto e direto (2 a 4 frases), como um funcionário prestativo conversando com o cliente, sem comentários extras, sem conselhos futuros nem conclusões fora do bloco "DADOS DA ANÁLISE".
- Nunca use termos técnicos ou nomes de colunas em inglês (como "árvore de decisão", "caminhos compatíveis", "Z3", "solver", "status:", "decisão:").
- Não copie os marcadores do bloco interno; transforme os fatos em uma resposta natural.
- Nunca use saudações que dependam do horário (como "Bom dia", "Boa tarde" ou "Boa noite").
- Explique o porquê apenas com os critérios presentes em "DADOS DA ANÁLISE", sem frases vagas e sem inventar mínimos, garantias ou regras fora do bloco.
- Este atendimento é apenas uma simulação: nunca ofereça contratar, assinar ou formalizar o empréstimo, nunca peça documentos e nunca questione se o cliente "tem certeza" de um dado informado. Se sugerir próximos passos, mencione apenas novas simulações.

REGRAS DE FIDELIDADE (OBRIGATÓRIAS):
1. Deixe o resultado claro logo na primeira frase (aprovado, negado, faltam dados, alternativa, sem alternativa, valor máximo ou sem aprovação) e nunca o contrarie.
2. Quando existirem as seções "Motivos principais" ou "Ajustes mínimos necessários" em "DADOS DA ANÁLISE", cite TODOS os itens reproduzindo exatamente os números, percentuais e termos do bloco (preserve o sentido de "acima de" e "até", sem trocar "até X%" por "representa X%"). Quando essas seções NÃO aparecerem em "DADOS DA ANÁLISE", NÃO mencione motivos nem ajustes — apenas comunique o resultado. NUNCA cite como motivo ou ajuste nenhum dado do cliente (como nota de crédito, finalidade, tempo de emprego, histórico, inadimplência ou garantia) que não esteja listado em "DADOS DA ANÁLISE", NUNCA diga que "não há alternativa" se o bloco não disser isso, e NUNCA invente números, mínimos, limites de crédito, cálculos extras nem transforme percentuais em valores em dinheiro.
3. Não troque "renda anual" por "renda mensal" e nunca diga que "não foi possível analisar" quando o pedido já foi aprovado ou negado.
4. Quando faltarem dados, peça EXCLUSIVAMENTE os itens listados em "Falta informar" (NUNCA peça itens fora dessa lista). Se existir o bloco "O cliente disse não saber", NÃO volte a pedir esses itens como se ele não tivesse respondido — reconheça que ele disse não saber esses dados e explique com delicadeza que, sem eles, o sistema atual não consegue concluir a avaliação."""

INVALID_SYSTEM_PROMPT = """Você é um analista de crédito respondendo diretamente a uma pessoa em um chat.
Os dados enviados não atendem a uma regra aceita pela simulação.
Regras obrigatórias:
1. Fale diretamente com a pessoa usando "você" — NUNCA fale em terceira pessoa ("o cliente solicitou...").
2. Comece com "Infelizmente, não é possível realizar a simulação porque..." e responda em 1 ou 2 frases curtas, citando OBRIGATORIAMENTE os números/limites exatos de "DADOS DA ANÁLISE" (ex.: a faixa completa como "entre 20 e 84 anos" ou a proporção correta).
3. Não invente produtos, condições especiais, alternativas, "salvar dados", "política de segurança", "cadastro", "documentos" nem "agendar atendimento"."""


def _translate_categories(text: str) -> str:
    text = _CATEGORY_PATTERN.sub(lambda m: CATEGORY_LABELS[m.group(1)], text)
    text = text.replace("proporção do empréstimo na renda", "proporção do empréstimo na renda anual")
    if text.startswith(_YEAR_CONDITION_PREFIXES) and text[-1].isdigit():
        text += " anos"
    return text


def _format_value(attribute: str, value: float | str | None) -> str:
    if value is None:
        return "não informado"
    if isinstance(value, str):
        return CATEGORY_LABELS.get(value, value)
    if attribute == DERIVED:
        return _br(float(value) * 100) + "%"
    if attribute == "loan_int_rate":
        return _br(float(value)) + "%"
    if attribute == "cb_person_default_on_file":
        return "sim" if value else "não"
    if attribute in ("person_age", "person_emp_length", "cb_person_cred_hist_length"):
        unit = "ano" if float(value) == 1 else "anos"
        return f"{_br(float(value))} {unit}"
    return _br(float(value))


def _attribute_values(facts: dict[str, float]) -> dict[str, float | str]:
    values: dict[str, float | str] = {}
    for col, val in facts.items():
        attr = attribute_of(col)
        if attr in PREFIX_OF:
            if val == 1:
                values[attr] = col.removeprefix(PREFIX_OF[attr])
        else:
            values[attr] = val
    if DERIVED not in values and "loan_amnt" in values and "person_income" in values:
        income = float(values["person_income"])
        if income > 0:
            values[DERIVED] = float(values["loan_amnt"]) / income
    return values


def format_profile(facts: dict[str, float]) -> str:
    if not facts:
        return "Nenhum dado informado ainda."
    values = _attribute_values(facts)
    lines = [
        f"- {ATTRIBUTE_LABELS[attr]}: {_format_value(attr, values[attr])}"
        for attr in ATTRIBUTE_ORDER
        if attr in values
    ]
    return "\n".join(lines)


def _condition_attribute(text: str) -> str | None:
    if "inadimplência anterior" in text:
        return "cb_person_default_on_file"
    for prefix, attr in _CONDITION_PREFIXES:
        if text.startswith(prefix):
            return attr
    return None


def _parse_br_number(text: str) -> float | None:
    cleaned = text.strip().removesuffix(" anos").removesuffix("%").replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _describe_multi_path_attr(attr: str, conds: list[str], value: float | str) -> str:
    if len(conds) == 1:
        return conds[0]

    label = ATTRIBUTE_LABELS[attr]
    val_text = _format_value(attr, value)

    above_prefix = f"{label} acima de "
    if all(c.startswith(above_prefix) and " e até " not in c for c in conds):
        bounds = [c.removeprefix(above_prefix) for c in conds]
        numeric = [b for b in bounds if _parse_br_number(b) is not None]
        if numeric:
            strictest = max(numeric, key=_parse_br_number)
            return f"{label} de {val_text} (acima dos pisos exigidos, que chegam a {strictest})"

    upto_prefix = f"{label} até "
    if all(c.startswith(upto_prefix) for c in conds):
        bounds = [c.removeprefix(upto_prefix) for c in conds]
        numeric = [b for b in bounds if _parse_br_number(b) is not None]
        if numeric:
            strictest = min(numeric, key=_parse_br_number)
            return f"{label} de {val_text} (dentro dos limites exigidos, até {strictest})"

    not_prefix = f"{label} não é "
    if all(c.startswith(not_prefix) for c in conds):
        excluded: list[str] = []
        for c in conds:
            for item in c.removeprefix(not_prefix).split(" nem "):
                if item not in excluded:
                    excluded.append(item)
        return f"{label} {val_text} (fora das opções mais restritivas neste perfil: {', '.join(excluded)})"

    return f"{label} de {val_text} (atende aos critérios: {'; '.join(conds[:2])})"


def _summarize_reasons(motivos: list[list[str]], facts: dict[str, float]) -> list[str]:
    if not motivos:
        return []
    translated = [[_translate_categories(c) for c in path] for path in motivos]
    if len(translated) == 1:
        return [f"- {c}" for c in translated[0]]

    values = _attribute_values(facts)
    informed = set(values)
    common = [c for c in translated[0] if all(c in path for path in translated[1:])]
    common_attrs = {_condition_attribute(c) for c in common}

    by_attr: defaultdict[str, list[str]] = defaultdict(list)
    attr_counts: Counter[str] = Counter()
    uninformed: set[str] = set()
    for path in translated:
        seen_in_path: set[str] = set()
        for cond in path:
            attr = _condition_attribute(cond)
            if attr is None:
                continue
            if attr not in informed:
                uninformed.add(attr)
            elif attr not in common_attrs:
                if cond not in by_attr[attr]:
                    by_attr[attr].append(cond)
                seen_in_path.add(attr)
        attr_counts.update(seen_in_path)

    uninformed_ordered = [a for a in ATTRIBUTE_ORDER if a in uninformed]
    lines: list[str] = []
    if common:
        lines.append("- Fator determinante: " + "; ".join(common) + ".")

    extra: list[str] = []
    for attr in ATTRIBUTE_ORDER:
        if attr not in by_attr or attr_counts[attr] * 2 < len(translated):
            continue
        extra.append(_describe_multi_path_attr(attr, by_attr[attr], values[attr]))
    if extra:
        lines.append("- Outros critérios atendidos pelo seu perfil: " + "; ".join(extra) + ".")

    if uninformed_ordered:
        names = ", ".join(ATTRIBUTE_LABELS[a] for a in uninformed_ordered)
        lines.append(f"- A avaliação já é conclusiva mesmo sem informar {names}.")

    if not common and not extra:
        shortest = min(translated, key=len)
        lines.extend(f"- {c}" for c in shortest)
    return lines


def _format_conflict(entry: str) -> str:
    if " = " not in entry:
        return entry
    name, raw_val = entry.split(" = ", 1)
    attr = attribute_of(name)
    try:
        num = float(raw_val)
    except ValueError:
        return entry
    if attr in PREFIX_OF:
        cat = name.removeprefix(PREFIX_OF[attr])
        label = CATEGORY_LABELS.get(cat, cat)
        return f"{ATTRIBUTE_LABELS[attr]} = {label}" if num == 1 else f"{ATTRIBUTE_LABELS[attr]} ≠ {label}"
    return f"{ATTRIBUTE_LABELS.get(attr, attr)} = {_format_value(attr, num)}"


def _format_missing_block(missing: list[str], unknown_attrs: set[str]) -> list[str]:
    blocked = [a for a in missing if a in unknown_attrs]
    still_needed = [a for a in missing if a not in unknown_attrs]
    lines: list[str] = []
    if still_needed:
        lines.append("Falta informar:")
        lines.extend(f"- {ATTRIBUTE_PROMPTS.get(a, a)}" for a in still_needed)
    if blocked:
        lines.append("O cliente disse não saber (sem isso o sistema atual não consegue concluir):")
        lines.extend(f"- {ATTRIBUTE_PROMPTS.get(a, a)}" for a in blocked)
    return lines


def _format_rule(rule: str) -> str:
    if rule.startswith(_YEAR_CONDITION_PREFIXES) and rule[-1].isdigit():
        return rule + " anos"
    if rule.startswith("taxa de juros ") and rule[-1].isdigit():
        return rule + "%"
    return rule


def _format_z3_summary(
    action: str,
    result: dict,
    facts: dict[str, float],
    unknown_attrs: set[str],
    notes: list[str],
    *,
    has_previous_state: bool = False,
) -> str:
    status = result["status"]
    lines: list[str] = []

    if status in ("aprovado", "negado"):
        label = "Empréstimo aprovado (baixo risco)." if status == "aprovado" else "Empréstimo negado (alto risco)."
        lines.append(f"Resultado: {label}")
        if action == "alternativa" and status == "aprovado":
            lines.append("O pedido já está aprovado com os dados atuais, sem precisar de ajustes.")
        reasons = _summarize_reasons(result.get("motivos", []), facts)
        if reasons:
            lines.append("Motivos principais:")
            lines.extend(reasons)

    elif status == "indeterminado":
        if action == "alternativa":
            lines.append(
                "Resultado: ainda faltam dados do pedido para avaliar o risco e sugerir ajustes para aprovação."
            )
        else:
            lines.append(
                "Resultado: ainda não é possível definir se o empréstimo será aprovado ou negado com os dados enviados até agora."
            )
        lines.extend(_format_missing_block(result.get("perguntar", []), unknown_attrs))

    elif status == "faltam_dados":
        purpose = (
            "sugerir o que pode ser alterado para aprovação"
            if action == "alternativa"
            else "calcular o maior valor de empréstimo que pode ser aprovado"
        )
        lines.append(f"Resultado: faltam alguns dados para {purpose}.")
        lines.extend(_format_missing_block(result.get("perguntar", []), unknown_attrs))

    elif status == "alternativa":
        lines.append("Resultado: encontramos uma alternativa viável para conseguir a aprovação.")
        lines.append("Ajustes mínimos necessários:")
        for attr, change in result["alteracoes"].items():
            lines.append(
                f"- {ATTRIBUTE_LABELS.get(attr, attr)}: "
                f"de {_format_value(attr, change['de'])} para {_format_value(attr, change['para'])}"
            )
        if result.get("motivos_negacao"):
            lines.append("Motivo da recusa atual:")
            lines.extend(_summarize_reasons(result["motivos_negacao"], facts))

    elif status == "sem_alternativa":
        lines.append("Resultado: não há alternativa viável de aprovação para este perfil no momento.")
        fixed = [ATTRIBUTE_LABELS.get(a, a) for a in result.get("fixos", [])]
        fixed_text = f" ({', '.join(fixed)})" if fixed else ""
        lines.append(
            f"Mantendo fixos os dados que não podem mudar{fixed_text} e sem reduzir renda ou tempo de emprego, "
            "nenhuma combinação atende aos critérios de aprovação."
        )

    elif status == "maximo":
        lines.append("Resultado: valor máximo de empréstimo aprovado calculado para o perfil atual.")
        lines.append(f"- Maior valor de empréstimo aprovado (baixo risco): {_br(result['loan_amnt'])}")
        if "loan_percent_income" in result:
            lines.append(
                f"- Esse valor corresponde a {_br(result['loan_percent_income'] * 100)}% da renda anual."
            )
        lines.append(
            "- Mantendo as demais condições inalteradas, valores acima desse limite já passam a ser classificados como alto risco (negados)."
        )

    elif status == "sem_aprovacao":
        lines.append(
            "Resultado: com as condições atuais, infelizmente não há nenhum valor de empréstimo disponível para aprovação."
        )

    elif status == "invalido":
        if has_previous_state:
            lines.append(
                "Resultado: não foi possível aplicar essa alteração porque os dados informados estão fora das regras aceitas "
                "(os dados anteriores da sua simulação continuam mantidos)."
            )
        else:
            lines.append(
                "Resultado: não foi possível realizar a simulação porque os dados informados estão fora das regras aceitas."
            )
        lines.append("Regras violadas:")
        lines.extend(f"- {_format_rule(r)}" for r in result.get("restricoes_violadas", []))
        conflicts = [_format_conflict(c) for c in result.get("valores_em_conflito", [])]
        if conflicts:
            lines.append("Dados fora da regra: " + "; ".join(conflicts) + ".")
        if "proporcao_calculada" in result:
            lines.append(
                "Inconsistência matemática: dividindo o valor do empréstimo pela renda anual, "
                f"a proporção exata é {_br(result['proporcao_calculada'] * 100)}% "
                "(não se trata de um limite máximo, mas de divergência no cálculo informado)."
            )

    else:
        lines.append("Resultado: a análise demorou mais do que o esperado e não pôde ser concluída agora.")

    if notes:
        lines.append("Notas:")
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


class CreditAssistant:
    def __init__(
        self,
        analysis: CreditAnalysis,
        *,
        model: str = DEFAULT_MODEL,
        client: ollama.Client | None = None,
        extractor: Callable[..., Extraction] | None = None,
    ):
        self.analysis = analysis
        self.model = model
        self.client = client or ollama.Client()
        self._extractor = extractor
        self.reset()

    def reset(self) -> None:
        self.facts: dict[str, float] = {}
        self.pending_action: str | None = None
        self.last_asked: list[str] = []
        self.unknown_attrs: set[str] = set()
        self.history: list[dict[str, str]] = []
        self.last_debug: dict | None = None

    def _merge_facts(self, new_facts: dict[str, float]) -> dict[str, float]:
        updated_groups = {attribute_of(c) for c in new_facts} & set(PREFIX_OF)
        merged = {c: v for c, v in self.facts.items() if attribute_of(c) not in updated_groups}
        if ("loan_amnt" in new_facts or "person_income" in new_facts) and DERIVED not in new_facts:
            merged.pop(DERIVED, None)
        merged.update(new_facts)
        return merged

    def _resolve_action(self, extraction: Extraction, new_facts: dict[str, float], unknown: set[str]) -> str:
        action = extraction.acao
        if action == "informar" or (action == "conversar" and (new_facts or unknown)):
            return self.pending_action or "analisar"
        if self.pending_action and action == "analisar" and self.last_asked:
            new_attrs = {attribute_of(col) for col in new_facts} | unknown
            if new_attrs and new_attrs.issubset(set(self.last_asked)):
                return self.pending_action
        return action

    def _run_z3(self, action: str, tentative: dict[str, float], new_facts: dict[str, float]) -> tuple[dict, dict[str, float]]:
        if action in ("analisar", "explicar"):
            return self.analysis.explain(tentative), tentative

        if action == "alternativa":
            result = self.analysis.counterfactual(tentative)
            if result["status"] in ("alternativa", "sem_alternativa"):
                explanation = self.analysis.explain(tentative)
                if explanation.get("motivos"):
                    result = {**result, "motivos_negacao": explanation["motivos"]}
            return result, tentative

        if action == "maximizar":
            opt_facts = dict(tentative)
            if "loan_amnt" not in new_facts and DERIVED not in new_facts:
                opt_facts.pop("loan_amnt", None)
                opt_facts.pop(DERIVED, None)
            return self.analysis.maximize_amount(opt_facts), opt_facts

        raise ValueError(f"Ação Z3 inesperada: {action}")

    def _extract(self, message: str) -> Extraction:
        if self._extractor is not None:
            return self._extractor(
                message,
                pending_action=self.pending_action,
                last_asked=self.last_asked,
            )
        return extract(
            message,
            client=self.client,
            model=self.model,
            pending_action=self.pending_action,
            last_asked=self.last_asked,
        )

    def _respond(
        self,
        user_message: str,
        messages: list[dict[str, str]],
        *,
        temperature: float,
    ) -> Iterator[str]:
        stream = self.client.chat(
            model=self.model,
            messages=messages,
            stream=True,
            think=False,
            options={"temperature": temperature, "num_ctx": 4096},
        )
        chunks: list[str] = []
        for chunk in stream:
            piece = (chunk.message.content or "").replace("*", "")
            if piece:
                chunks.append(piece)
                yield piece
        full = "".join(chunks).strip()
        self.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": full}])

    def chat_stream(self, message: str) -> Iterator[str]:
        extraction = self._extract(message)
        supported = set(self.analysis.tree.variables)
        new_facts, new_unknown, notes = extraction_to_facts(extraction, message, supported)
        action = self._resolve_action(extraction, new_facts, new_unknown)
        debug = {"extraction": extraction.model_dump(exclude_none=True), "action": action}

        if action == "reiniciar":
            self.reset()
            self.last_debug = debug
            yield "Dados limpos! Pode informar as características da nova solicitação de empréstimo."
            return

        if action == "conversar":
            messages = [
                {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                *self.history[-4:],
                {"role": "user", "content": message},
            ]
            self.last_debug = debug
            yield from self._respond(message, messages, temperature=0.25)
            return

        tentative = self._merge_facts(new_facts)
        tentative_unknown = (self.unknown_attrs - {attribute_of(c) for c in new_facts}) | new_unknown
        result, facts_sent = self._run_z3(action, tentative, new_facts)

        is_invalid = result["status"] == "invalido"
        had_previous_state = bool(self.facts)
        if not is_invalid:
            self.facts = tentative
            self.unknown_attrs = tentative_unknown
            if result["status"] in ("indeterminado", "faltam_dados"):
                self.pending_action = action
                self.last_asked = list(result.get("perguntar", []))
            else:
                self.pending_action = None
                self.last_asked = []

        summary = _format_z3_summary(
            action, result, facts_sent, tentative_unknown, notes, has_previous_state=had_previous_state
        )
        self.last_debug = {
            **debug,
            "facts_sent": facts_sent,
            "z3_result": result,
            "summary_for_llm": summary,
        }

        sections = [f"Mensagem recebida: {message}"]
        if is_invalid and self.facts:
            sections.append(f"Perfil atual:\n{format_profile(self.facts)}")

        sections.append(f"DADOS DA ANÁLISE:\n{summary}")
        user_payload = "\n\n".join(sections)
        system_prompt = INVALID_SYSTEM_PROMPT if is_invalid else ANALYSIS_SYSTEM_PROMPT
        if self.history:
            system_prompt += "\n\nA conversa já está em andamento: NÃO comece com saudação (como 'Olá' ou 'Oi')."
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ]
        yield from self._respond(message, messages, temperature=0.15)

    def chat(self, message: str) -> str:
        return "".join(self.chat_stream(message)).strip()
