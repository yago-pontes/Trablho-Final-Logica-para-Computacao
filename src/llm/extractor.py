from __future__ import annotations

import re
from typing import Literal

import ollama
from pydantic import BaseModel, Field

from core.credit_analysis import _br, attribute_of

DEFAULT_MODEL = "gemma4-unsloth:e2b"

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
_NUMBER_CUE = re.compile(
    r"\d|\b(zero|um|uma|dois|duas|tr[eê]s|quatro|cinco|seis|sete|oito|nove|dez|"
    r"onze|doze|treze|catorze|quatorze|quinze|dezesseis|dezessete|dezoito|dezenove|"
    r"vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta|noventa|cem|cento|"
    r"duzentos|trezentos|quatrocentos|quinhentos|mil|meio|meia)\b",
    re.I,
)
_PERSONAL_CUE = re.compile(r"\b(pesso(?:al|ais)|uso\s+pr[oó]prio|particular(?:es)?)\b", re.I)


class IntentExtraction(BaseModel):
    """Passo 1: classifica apenas a intenção do usuário."""

    acao: Action


class DataExtraction(BaseModel):
    """Passo 2: extrai apenas os dados de crédito (sem validar domínios; o Z3 valida)."""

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


class Extraction(DataExtraction):
    """Saída estruturada completa do estágio de compreensão."""

    acao: Action


ACTIONS_WITHOUT_DATA = frozenset({"conversar", "reiniciar", "explicar", "alternativa"})

INTENT_SYSTEM_PROMPT = """Você é um classificador de intenção para um sistema de análise de crédito.
Leia a mensagem do usuário e retorne SOMENTE {"acao": "..."} escolhendo UMA das 7 ações:

- "analisar": usuário informa dados pessoais/financeiros ou pede um empréstimo com valor específico (ex.: "quero 10 mil", "preciso de 8 mil para cirurgia"), inclusive com valores estranhos ou negativos, quando NÃO há [Contexto] aguardando dados. Se o usuário informar um valor específico de empréstimo que deseja pedir, é SEMPRE "analisar" (NUNCA "maximizar").
- "maximizar": usuário pergunta explicitamente qual o MAIOR VALOR ou LIMITE MÁXIMO de empréstimo que pode conseguir (sem informar um valor fixo desejado, mesmo que informe outros dados antes da pergunta).
- "explicar": usuário pergunta POR QUE o pedido foi aprovado ou negado (motivo da decisão).
- "alternativa": usuário pergunta O QUE MUDAR / ALTERAR / FAZER para conseguir aprovação ou baixo risco.
- "informar": há [Contexto: aguardando dados...] e o usuário responde com dados pedidos ou diz não saber algum campo.
- "reiniciar": SOMENTE quando o usuário pedir explicitamente para limpar, apagar ou recomeçar a simulação do zero. Nunca use "reiniciar" só porque um número parece inválido ou negativo.
- "conversar": saudação, agradecimento, pergunta geral sobre como o sistema funciona (sem informar dados), OU qualquer pedido fora de empréstimos (programação, receitas, política, dúvidas gerais etc.).

EXEMPLOS:
Entrada: "Tenho 22 anos e renda de 5900 por mês."
Saída: {"acao":"analisar"}

Entrada: "Pago aluguel e tenho 29 anos."
Saída: {"acao":"analisar"}

Entrada: "Taxa de juros de 12% e nota C."
Saída: {"acao":"analisar"}

Entrada: "Preciso de 12 mil para reformar a casa."
Saída: {"acao":"analisar"}

Entrada: "Tenho 32 anos, renda anual de 78 mil e quero um empréstimo pessoal de 15 mil."
Saída: {"acao":"analisar"}

Entrada: "Tenho 180 anos e renda de -500."
Saída: {"acao":"analisar"}

Entrada: "Tenho 35 anos, ganho 80 mil por ano e nunca tive inadimplência. Qual o maior empréstimo para abrir um negócio que consigo?"
Saída: {"acao":"maximizar"}

Entrada: "Qual o maior valor de empréstimo que eu consigo com esse perfil?"
Saída: {"acao":"maximizar"}

Entrada: "Por que meu pedido foi negado?"
Saída: {"acao":"explicar"}

Entrada: "Foi negado. O que eu preciso mudar para conseguir aprovação?"
Saída: {"acao":"alternativa"}

Entrada: "[Contexto: aguardando dados para analisar — campos pedidos: moradia, finalidade, valor_emprestimo]\nMensagem: Quero 15 mil para estudar."
Saída: {"acao":"informar"}

Entrada: "[Contexto: aguardando dados para maximizar — campos pedidos: moradia, tempo_emprego, classificacao_credito]\nMensagem: Trabalho há 4 anos e não sei minha classificação."
Saída: {"acao":"informar"}

Entrada: "Quero limpar tudo e começar de novo."
Saída: {"acao":"reiniciar"}

Entrada: "Olá, quais dados você precisa para simular?"
Saída: {"acao":"conversar"}

Entrada: "Me ajude a escrever um código em Python."
Saída: {"acao":"conversar"}
"""

DATA_SYSTEM_PROMPT = """Você é um extrator de dados de crédito. Preencha SOMENTE o JSON do schema.

REGRAS:
1. Extraia APENAS o que foi dito explicitamente na mensagem atual. Use null para o restante; nunca chute ou copie valores dos exemplos.
2. Só multiplique por 1000 se "mil" ou "k" aparecer explicitamente ("78 mil" -> 78000). Sem "mil"/"k", copie o número exato ("empréstimo de 50" -> 50, "2500" -> 2500).
3. Preserve valores negativos ou estranhos exatamente como informados (ex.: idade 200, renda -500).
4. Renda (renda e periodo_renda): preencha SOMENTE quando citar renda/salário/ganho/faturamento. Copie o número literal SEM multiplicar ou dividir por 12. periodo_renda: "MENSAL" ("por mês"/"mensal") ou "ANUAL" ("anual"/"por ano").
5. taxa_juros: pontos percentuais ("14,5%" -> 14.5). proporcao_renda: fração decimal ("50% da renda" -> 0.5), só se citada explicitamente.
6. inadimplencia_anterior: "nunca tive"/"nome limpo" -> false; "já fiquei inadimplente" -> true; não citado -> null.
7. moradia: aluguel -> ALUGUEL; casa própria/quitada -> PROPRIA; financiada/hipoteca -> FINANCIADA; mora com pais/cedida/outro -> OUTRA; não citada -> null.
8. finalidade: "empréstimo pessoal"/pessoal -> PESSOAL; estudar/curso -> EDUCACAO; saúde/médico/cirurgia -> MEDICO; abrir negócio/empreender -> NEGOCIOS; reforma/melhorar casa -> REFORMA; pagar/consolidar dívidas -> CONSOLIDACAO_DIVIDAS. Se disser apenas "empréstimo" sem motivo, use null.
9. classificacao_credito: "A" a "G" se citar nota/classificação/grade; senão null.
10. nao_sabe: inclua SOMENTE campos que o usuário disse explicitamente não saber. Campos apenas omitidos NÃO entram.

EXEMPLOS:
Entrada: "Tenho 32 anos, renda anual de 78 mil e trabalho há cinco anos. Quero um empréstimo pessoal de 15 mil. Nunca tive inadimplência."
Saída: {"idade":32,"renda":78000,"periodo_renda":"ANUAL","moradia":null,"tempo_emprego":5,"finalidade":"PESSOAL","classificacao_credito":null,"valor_emprestimo":15000,"taxa_juros":null,"proporcao_renda":null,"inadimplencia_anterior":false,"tempo_historico_credito":null,"nao_sabe":[]}

Entrada: "Quero um empréstimo de 50, taxa de juros de 12% e tenho nota C."
Saída: {"idade":null,"renda":null,"periodo_renda":null,"moradia":null,"tempo_emprego":null,"finalidade":null,"classificacao_credito":"C","valor_emprestimo":50,"taxa_juros":12,"proporcao_renda":null,"inadimplencia_anterior":null,"tempo_historico_credito":null,"nao_sabe":[]}

Entrada: "Ganho 3200 por mês, pago aluguel e quero 12 mil com proporção de 25% da renda."
Saída: {"idade":null,"renda":3200,"periodo_renda":"MENSAL","moradia":"ALUGUEL","tempo_emprego":null,"finalidade":null,"classificacao_credito":null,"valor_emprestimo":12000,"taxa_juros":null,"proporcao_renda":0.25,"inadimplencia_anterior":null,"tempo_historico_credito":null,"nao_sabe":[]}

Entrada: "[Contexto: aguardando dados para maximizar — campos pedidos: moradia, tempo_emprego, classificacao_credito]\nMensagem: Trabalho há 4 anos e não sei minha classificação."
Saída: {"idade":null,"renda":null,"periodo_renda":null,"moradia":null,"tempo_emprego":4,"finalidade":null,"classificacao_credito":null,"valor_emprestimo":null,"taxa_juros":null,"proporcao_renda":null,"inadimplencia_anterior":null,"tempo_historico_credito":null,"nao_sabe":["classificacao_credito"]}

Entrada: "Qual é o maior valor de empréstimo que posso conseguir com esse perfil?"
Saída: {"idade":null,"renda":null,"periodo_renda":null,"moradia":null,"tempo_emprego":null,"finalidade":null,"classificacao_credito":null,"valor_emprestimo":null,"taxa_juros":null,"proporcao_renda":null,"inadimplencia_anterior":null,"tempo_historico_credito":null,"nao_sabe":[]}
"""


def _require_all(model_cls: type[BaseModel]) -> dict:
    """Exige todas as chaves (aceitando null) para o modelo local avaliar todos os campos sem pular nenhum."""
    schema = model_cls.model_json_schema()
    schema["required"] = list(schema["properties"].keys())
    return schema


INTENT_SCHEMA = _require_all(IntentExtraction)
DATA_SCHEMA = _require_all(DataExtraction)


def _clean_json(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    return cleaned


def _format_user_content(
    message: str,
    pending_action: str | None = None,
    last_asked: list[str] | None = None,
) -> str:
    if not pending_action and not last_asked:
        return message
    asked_fields = [ATTRIBUTE_TO_FIELD[a] for a in (last_asked or []) if a in ATTRIBUTE_TO_FIELD]
    parts = []
    if pending_action:
        parts.append(f"aguardando dados para {pending_action}")
    if asked_fields:
        parts.append("campos pedidos: " + ", ".join(asked_fields))
    return f"[Contexto: {' — '.join(parts)}]\nMensagem: {message}"


def classify_intent(
    user_content: str,
    *,
    client: ollama.Client,
    model: str = DEFAULT_MODEL,
) -> Action:
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        format=INTENT_SCHEMA,
        think=False,
        options={"temperature": 0, "num_ctx": 4096},
    )
    raw = _clean_json(response.message.content or "")
    return IntentExtraction.model_validate_json(raw).acao


def extract_data(
    user_content: str,
    *,
    client: ollama.Client,
    model: str = DEFAULT_MODEL,
) -> DataExtraction:
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": DATA_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        format=DATA_SCHEMA,
        think=False,
        options={"temperature": 0, "num_ctx": 4096},
    )
    raw = _clean_json(response.message.content or "")
    return DataExtraction.model_validate_json(raw)


def extract(
    message: str,
    *,
    client: ollama.Client,
    model: str = DEFAULT_MODEL,
    pending_action: str | None = None,
    last_asked: list[str] | None = None,
) -> Extraction:
    user_content = _format_user_content(message, pending_action, last_asked)
    action = classify_intent(user_content, client=client, model=model)
    if action in ACTIONS_WITHOUT_DATA:
        return Extraction(acao=action)
    data = extract_data(user_content, client=client, model=model)
    return Extraction(acao=action, **data.model_dump())


def extraction_to_facts(
    extraction: Extraction,
    raw_message: str = "",
    supported_columns: set[str] | None = None,
) -> tuple[dict[str, float], set[str], list[str]]:
    facts: dict[str, float] = {}
    notes: list[str] = []
    has_number = not raw_message or bool(_NUMBER_CUE.search(raw_message))

    if has_number and extraction.idade is not None:
        facts["person_age"] = extraction.idade

    if has_number and extraction.renda is not None:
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

    if has_number and extraction.tempo_emprego is not None:
        facts["person_emp_length"] = extraction.tempo_emprego
    if has_number and extraction.valor_emprestimo is not None:
        facts["loan_amnt"] = extraction.valor_emprestimo
    if has_number and extraction.taxa_juros is not None:
        facts["loan_int_rate"] = extraction.taxa_juros
    if has_number and extraction.tempo_historico_credito is not None:
        facts["cb_person_cred_hist_length"] = extraction.tempo_historico_credito
    if extraction.inadimplencia_anterior is not None:
        facts["cb_person_default_on_file"] = 1 if extraction.inadimplencia_anterior else 0

    if has_number and extraction.proporcao_renda is not None:
        ratio = extraction.proporcao_renda
        # Corrige quando o modelo retorna pontos percentuais (ex.: 50 para "50%") em vez de fração (0.5).
        num_pattern = re.escape(f"{ratio:g}").replace(r"\.", r"[.,]")
        if ratio > 1 and re.search(rf"(?<!\d){num_pattern}(?:[.,]0+)?\s*(%|por\s*cento|porcento)", raw_message, re.I):
            ratio = round(ratio / 100, 6)
        facts["loan_percent_income"] = ratio

    if extraction.moradia is not None:
        facts["PHO_" + HOME_OWNERSHIP_MAP[extraction.moradia]] = 1
    if extraction.finalidade is not None:
        if extraction.finalidade != "PESSOAL" or not raw_message or _PERSONAL_CUE.search(raw_message):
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
