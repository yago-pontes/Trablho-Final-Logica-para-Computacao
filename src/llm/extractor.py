from __future__ import annotations

import re
from typing import Literal

import ollama
from pydantic import BaseModel, Field

from core.credit_analysis import _br, attribute_of

DEFAULT_MODEL = "qwen3.5:2b"

Action = Literal[
    "analisar",
    "explicar",
    "alternativa",
    "maximizar",
    "informar",
    "reiniciar",
    "conversar",
]
HomeOwnership = Literal["ALUGUEL", "PROPRIA", "FINANCIADA", "OUTRA"]
LoanIntent = Literal[
    "PESSOAL",
    "EDUCACAO",
    "MEDICO",
    "NEGOCIOS",
    "REFORMA",
    "CONSOLIDACAO_DIVIDAS",
]
LoanGrade = Literal["A", "B", "C", "D", "E", "F", "G"]
IncomePeriod = Literal["ANUAL", "MENSAL"]
UnknownField = Literal[
    "idade",
    "renda_anual",
    "moradia",
    "tempo_emprego",
    "finalidade",
    "classificacao_credito",
    "valor_emprestimo",
    "taxa_juros",
    "inadimplencia_anterior",
    "tempo_historico_credito",
]

HOME_OWNERSHIP_MAP = {
    "ALUGUEL": "RENT",
    "PROPRIA": "OWN",
    "FINANCIADA": "MORTGAGE",
    "OUTRA": "OTHER",
}
LOAN_INTENT_MAP = {
    "PESSOAL": "PERSONAL",
    "EDUCACAO": "EDUCATION",
    "MEDICO": "MEDICAL",
    "NEGOCIOS": "VENTURE",
    "REFORMA": "HOMEIMPROVEMENT",
    "CONSOLIDACAO_DIVIDAS": "DEBTCONSOLIDATION",
}
FIELD_TO_ATTRIBUTE = {
    "idade": "person_age",
    "renda_anual": "person_income",
    "moradia": "person_home_ownership",
    "tempo_emprego": "person_emp_length",
    "finalidade": "loan_intent",
    "classificacao_credito": "loan_grade",
    "valor_emprestimo": "loan_amnt",
    "taxa_juros": "loan_int_rate",
    "inadimplencia_anterior": "cb_person_default_on_file",
    "tempo_historico_credito": "cb_person_cred_hist_length",
}
ATTRIBUTE_TO_FIELD = {attr: field for field, attr in FIELD_TO_ATTRIBUTE.items()}

_UNKNOWN_CUE = re.compile(
    r"\b(n[aã]o\s+sei|desconhe[cç]o|n[aã]o\s+tenho|n[aã]o\s+informo|n[aã]o\s+lembro|sem\s+essa)\b",
    re.I,
)
_MONTHLY_CUE = re.compile(r"\b(por\s+m[eê]s|mensa(?:l|is))\b|/m[eê]s", re.I)


class Extraction(BaseModel):
    """Saída estruturada do estágio de compreensão (sem validar domínios; o Z3 valida)."""

    acao: Action
    idade: float | None = None
    renda: float | None = None
    periodo_renda: IncomePeriod | None = None
    moradia: HomeOwnership | None = None
    tempo_emprego: float | None = None
    finalidade: LoanIntent | None = None
    classificacao_credito: LoanGrade | None = None
    valor_emprestimo: float | None = None
    taxa_juros: float | None = None
    proporcao_renda: float | None = None
    inadimplencia_anterior: bool | None = None
    tempo_historico_credito: float | None = None
    nao_sabe: list[UnknownField] = Field(default_factory=list)


EXTRACTOR_SYSTEM_PROMPT = """Você é um extrator de dados para um sistema de análise de crédito.
Leia a mensagem do usuário e preencha SOMENTE o JSON seguindo o schema.

AÇÕES:
- "analisar": usuário pede avaliação de empréstimo ou simula novo valor/condição.
- "explicar": usuário pergunta por que foi aprovado ou negado.
- "alternativa": usuário pergunta o que mudar para conseguir aprovação / baixo risco.
- "maximizar": usuário pergunta qual o maior valor de empréstimo que pode conseguir.
- "informar": usuário apenas fornece ou corrige dados que foram solicitados antes.
- "reiniciar": usuário quer limpar os dados e começar nova simulação.
- "conversar": saudação, agradecimento ou pergunta geral sobre o sistema sem dados novos.

REGRAS RIGOROSAS:
1. Extraia APENAS o que o usuário mencionou explicitamente na mensagem atual. Use null para tudo que não foi citado. NUNCA invente ou chute valores (especialmente classificacao_credito).
2. Converta abreviações numéricas SOMENTE quando a palavra "mil" ou "k" aparecer explicitamente (ex.: "78 mil" -> 78000, "20 mil" -> 20000). Se NÃO houver "mil" nem "k", copie o número literalmente sem acrescentar zeros, mesmo que pareça baixo para um empréstimo (ex.: "empréstimo de 20" -> 20, "empréstimo de 50" -> 50, "empréstimo de 1500" -> 1500).
3. Preserve valores estranhos ou negativos exatamente como informados (ex.: renda -1000, idade 200); a validação é feita depois.
4. Renda: preencha renda com o número literal informado pelo usuário (NUNCA multiplique ou divida por 12) e periodo_renda com "MENSAL" (se disser "por mês" / "mensal") ou "ANUAL" (se disser "anual" / "por ano"). Se não mencionar renda, use null em ambos.
5. Taxa de juros (taxa_juros): número em pontos percentuais (ex.: "11%" -> 11, "14,5%" -> 14.5).
6. Proporção na renda (proporcao_renda): fração decimal (ex.: "50% da renda" -> 0.5, "25%" -> 0.25). Só preencha se o usuário informar essa proporção explicitamente.
7. Inadimplência (inadimplencia_anterior): "nunca tive inadimplência" / "nome limpo" -> false; "já fiquei inadimplente" -> true; não citado -> null.
8. Moradia: aluguel -> ALUGUEL; casa própria / quitada -> PROPRIA; financiada / hipoteca -> FINANCIADA; mora com pais / outro -> OUTRA.
9. Finalidade: pessoal -> PESSOAL; estudar / faculdade / curso -> EDUCACAO; saúde / médico / cirurgia -> MEDICO; abrir negócio / empreender / investir -> NEGOCIOS; reforma / melhorar casa -> REFORMA; pagar/quitar/consolidar dívidas -> CONSOLIDACAO_DIVIDAS. Se o usuário disser apenas "empréstimo" sem indicar o motivo, deixe finalidade como null (não assuma PESSOAL).
10. Só preencha nao_sabe se o usuário disser EXPLICITAMENTE que não sabe ou não tem um campo (ex.: "não sei minha classificação"). Nunca coloque em nao_sabe campos que o usuário apenas ainda não mencionou.

EXEMPLOS:
Entrada: "Tenho 32 anos, renda anual de 78 mil e trabalho há cinco anos. Quero solicitar um empréstimo pessoal de 15 mil. Nunca tive problemas de inadimplência."
Saída: {"acao":"analisar","idade":32,"renda":78000,"periodo_renda":"ANUAL","tempo_emprego":5,"finalidade":"PESSOAL","valor_emprestimo":15000,"inadimplencia_anterior":false,"nao_sabe":[]}

Entrada: "Tenho 28 anos e quero solicitar 20 mil para estudar."
Saída: {"acao":"analisar","idade":28,"finalidade":"EDUCACAO","valor_emprestimo":20000,"nao_sabe":[]}

Entrada: "Meu empréstimo foi classificado como de alto risco. O que precisaria mudar para que fosse classificado como de baixo risco?"
Saída: {"acao":"alternativa","nao_sabe":[]}

Entrada: "Tenho renda anual de 60 mil, 30 anos e nunca tive inadimplência. Qual é o maior empréstimo pessoal que poderia solicitar sem receber uma classificação de alto risco?"
Saída: {"acao":"maximizar","idade":30,"renda":60000,"periodo_renda":"ANUAL","finalidade":"PESSOAL","inadimplencia_anterior":false,"nao_sabe":[]}

Entrada: "[Contexto: aguardando dados para maximizar — campos pedidos: moradia, tempo_emprego, classificacao_credito]\nMensagem: Pago aluguel, trabalho há 4 anos e não sei minha classificação."
Saída: {"acao":"informar","moradia":"ALUGUEL","tempo_emprego":4,"nao_sabe":["classificacao_credito"]}

Entrada: "[Contexto: aguardando dados para analisar — campos pedidos: classificacao_credito]\nMensagem: classificação de risco D"
Saída: {"acao":"informar","classificacao_credito":"D","nao_sabe":[]}

Entrada: "Ganho 5 mil por mês, quero 15 mil com proporção de 50% da renda."
Saída: {"acao":"analisar","renda":5000,"periodo_renda":"MENSAL","valor_emprestimo":15000,"proporcao_renda":0.5,"nao_sabe":[]}
"""


def _extraction_schema() -> dict:
    """Exige todas as chaves (aceitando null) para o modelo 2B avaliar todos os campos sem pular nenhum."""
    schema = Extraction.model_json_schema()
    schema["required"] = list(schema["properties"].keys())
    return schema


EXTRACTION_SCHEMA = _extraction_schema()


def extract(
    message: str,
    *,
    client: ollama.Client,
    model: str = DEFAULT_MODEL,
    pending_action: str | None = None,
    last_asked: list[str] | None = None,
) -> Extraction:
    user_content = message
    if pending_action or last_asked:
        asked_fields = [ATTRIBUTE_TO_FIELD[a] for a in (last_asked or []) if a in ATTRIBUTE_TO_FIELD]
        parts = []
        if pending_action:
            parts.append(f"aguardando dados para {pending_action}")
        if asked_fields:
            parts.append("campos pedidos: " + ", ".join(asked_fields))
        user_content = f"[Contexto: {' — '.join(parts)}]\nMensagem: {message}"

    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        format=EXTRACTION_SCHEMA,
        think=False,
        options={"temperature": 0},
    )
    raw = (response.message.content or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    return Extraction.model_validate_json(raw)


def extraction_to_facts(
    extraction: Extraction,
    raw_message: str = "",
    supported_columns: set[str] | None = None,
) -> tuple[dict[str, float], set[str], list[str]]:
    facts: dict[str, float] = {}
    notes: list[str] = []

    if extraction.idade is not None:
        facts["person_age"] = extraction.idade

    if extraction.renda is not None:
        is_monthly = extraction.periodo_renda == "MENSAL" or (
            extraction.periodo_renda is None and bool(_MONTHLY_CUE.search(raw_message))
        )
        if is_monthly:
            annual = round(extraction.renda * 12, 2)
            facts["person_income"] = annual
            notes.append(
                f"considerada renda anual de {_br(annual)} "
                f"(equivalente a {_br(extraction.renda)} por mês)"
            )
        else:
            facts["person_income"] = extraction.renda

    if extraction.tempo_emprego is not None:
        facts["person_emp_length"] = extraction.tempo_emprego
    if extraction.valor_emprestimo is not None:
        facts["loan_amnt"] = extraction.valor_emprestimo
    if extraction.taxa_juros is not None:
        facts["loan_int_rate"] = extraction.taxa_juros
    if extraction.tempo_historico_credito is not None:
        facts["cb_person_cred_hist_length"] = extraction.tempo_historico_credito
    if extraction.inadimplencia_anterior is not None:
        facts["cb_person_default_on_file"] = 1 if extraction.inadimplencia_anterior else 0

    if extraction.proporcao_renda is not None:
        ratio = extraction.proporcao_renda
        # Corrige quando o modelo retorna pontos percentuais (ex.: 50 para "50%") em vez de fração (0.5).
        num_pattern = re.escape(f"{ratio:g}").replace(r"\.", r"[.,]")
        if ratio > 1 and re.search(rf"(?<!\d){num_pattern}(?:[.,]0+)?\s*(%|por\s*cento|porcento)", raw_message, re.I):
            ratio = round(ratio / 100, 6)
        facts["loan_percent_income"] = ratio

    if extraction.moradia is not None:
        facts["PHO_" + HOME_OWNERSHIP_MAP[extraction.moradia]] = 1
    if extraction.finalidade is not None:
        facts["LI_" + LOAN_INTENT_MAP[extraction.finalidade]] = 1
    if extraction.classificacao_credito is not None:
        facts["LG_" + extraction.classificacao_credito] = 1

    if supported_columns is not None:
        facts = {k: v for k, v in facts.items() if k in supported_columns}

    unknown: set[str] = set()
    if not raw_message or _UNKNOWN_CUE.search(raw_message):
        unknown = {FIELD_TO_ATTRIBUTE[f] for f in extraction.nao_sabe}
    unknown -= {attribute_of(col) for col in facts}
    return facts, unknown, notes
