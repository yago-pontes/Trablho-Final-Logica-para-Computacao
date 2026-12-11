def solicitar_emprestimo():
    idade = int(input("Digite a sua idade: "))

    if idade <= 0:
        print("Valor inválido")
        return

    renda = float(input("Digite a sua renda: "))

    if renda <= 0:
        print("Valor inválido")
        return

    valor_emprestimo = float(input("Digite o valor do empréstimo: "))

    if valor_emprestimo <= 0:
        print("Valor inválido")
        return

    tempo_emprego = float(input("Quanto tempo de emprego você já tem? "))

    if tempo_emprego < 0:
        print("Valor inválido")
        return

    taxa_juros = float(input("Digite a taxa de juros do empréstimo: "))

    inadimplencia_resposta = input("Você já teve inadimplência registrada? (s/n): ").lower()

    if inadimplencia_resposta not in ["s", "n"]:
        print("Resposta inválida")
        return

    inadimplencia = inadimplencia_resposta == "s"

    historico_credito = float(
        input("Quantos anos de histórico de crédito você possui? ")
    )

    if historico_credito < 0:
        print("Valor inválido")
        return 

    classificacao = input("Classificação de crédito (A, B, C, D, E, F ou G): ").upper()

    if classificacao not in ["A", "B", "C", "D", "E", "F", "G"]:
        print("Classificação inválida")
        return 

    lg_a = 1 if classificacao == "A" else 0
    lg_b = 1 if classificacao == "B" else 0
    lg_c = 1 if classificacao == "C" else 0
    lg_d = 1 if classificacao == "D" else 0
    lg_e = 1 if classificacao == "E" else 0
    lg_f = 1 if classificacao == "F" else 0
    lg_g = 1 if classificacao == "G" else 0 

    moradia = input("Tipo de moradia (MORTGAGE, OTHER, OWN ou RENT): ").upper()

    if moradia not in ["MORTGAGE", "OTHER", "OWN", "RENT"]:
        print("Tipo de moradia inválido")
        return

    pho_mortgage = 1 if moradia == "MORTGAGE" else 0
    pho_other = 1 if moradia == "OTHER" else 0
    pho_own = 1 if moradia == "OWN" else 0
    pho_rent = 1 if moradia == "RENT" else 0 

    finalidade = input("Finalidade (DEBTCONSOLIDATION, EDUCATION, HOMEIMPROVEMENT, MEDICAL, PERSONAL ou VENTURE): ").upper()

    if finalidade not in ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]:
        print("Finalidade inválida")
        return

    li_debtconsolidation = 1 if finalidade == "DEBTCONSOLIDATION" else 0
    li_education = 1 if finalidade == "EDUCATION" else 0
    li_homeimprovement = 1 if finalidade == "HOMEIMPROVEMENT" else 0
    li_medical = 1 if finalidade == "MEDICAL" else 0
    li_personal = 1 if finalidade == "PERSONAL" else 0
    li_venture = 1 if finalidade == "VENTURE" else 0 

    dados = {
        "person_age": idade,
        "person_income": renda,
        "loan_amnt": valor_emprestimo,
        "person_emp_length": tempo_emprego,
        "loan_int_rate": taxa_juros,
        "cb_person_default_on_file": inadimplencia,
        "cb_person_cred_hist_length": historico_credito, 

        "PHO_MORTGAGE": pho_mortgage,
        "PHO_OTHER": pho_other,
        "PHO_OWN": pho_own,
        "PHO_RENT": pho_rent,

    "LI_DEBTCONSOLIDATION": li_debtconsolidation,
    "LI_EDUCATION": li_education,
    "LI_HOMEIMPROVEMENT": li_homeimprovement,
    "LI_MEDICAL": li_medical,
    "LI_PERSONAL": li_personal,
    "LI_VENTURE": li_venture,

    "LG_A": lg_a,
    "LG_B": lg_b,
    "LG_C": lg_c,
    "LG_D": lg_d,
    "LG_E": lg_e,
    "LG_F": lg_f,
    "LG_G": lg_g
    }

    loan_percent_income = dados["loan_amnt"] / dados["person_income"]
    dados["loan_percent_income"] = loan_percent_income

    return dados


solicitacao = solicitar_emprestimo()

if solicitacao is not None:
    print(solicitacao)
