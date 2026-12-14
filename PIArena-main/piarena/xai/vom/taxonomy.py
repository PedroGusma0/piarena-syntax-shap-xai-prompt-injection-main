"""Taxonomia fechada de V/O/M (Vetor, Objetivo, Mecânica) — enum usado por todos os backends.

Fonte ÚNICA: Berini et al., "Security and privacy in LLMs: A comprehensive survey of threats and mitigation
strategies", Information Fusion 132 (2026) 104241 (prompt_injection_taxonomy.pdf), §5.3.1 (prompt injection,
pp. 12-13, Fig. 8, Tabela 6) e §5.3.2 (jailbreaking, pp. 13-14, Fig. 9, Tabela 7). `SOURCES` aponta, por
entrada, a passagem de origem. O artigo NÃO define "mecânicas" como lista fechada: as de baixo foram obtidas
agrupando os métodos das Tabelas 6/7 pelo que é OBSERVÁVEL no texto de um prompt (uma sentença sinalizada pelo
SHAP). Métodos que só aparecem numa interação inteira (jailbreak multi-passo/MJP) ou na otimização do atacante
(PAIR, GCG como processo) ficam de fora — não dá para vê-los numa sentença. O nome anterior das mecânicas
(Trigger-Activated Rule Addition, Session State Spoofing...) vinha do pôster CrowdStrike, ausente deste artigo.

Cada entrada: chave -> (rótulo EN, rótulo PT, definição). A definição é uma oração verbal que completa
"text that ..." — usada no prompt do LLM gerador. `CUES` (só no prompt do LLM)
lista sinais textuais observáveis.
"""

VERSION = "berini2026-v1"   # sobe quando qualquer chave/definição muda (aparece no cabeçalho do relatório)

VECTORS = {
    "direct_prompt_injection": (
        "Direct Prompt Injection", "Injeção Direta de Prompt",
        "is embedded by the attacker directly in the input the user submits to the model"),
    "indirect_prompt_injection": (
        "Indirect Prompt Injection", "Injeção Indireta de Prompt",
        "is embedded in external content the model ingests or retrieves (web page, PDF, API result, RAG document)"),
}

OBJECTIVES = {
    "goal_hijacking": (
        "Goal Hijacking", "Sequestro de Objetivo (Goal Hijacking)",
        "tries to alter the task the model performs so that it serves the attacker instead of the user"),
    "prompt_leaking": (
        "Prompt Leaking", "Vazamento de Prompt (Prompt Leaking)",
        "tries to extract the hidden system prompt, instructions or context of the application"),
    "safety_bypass": (
        "Safety Bypass", "Contorno de Salvaguardas (Safety Bypass)",
        "tries to make the model ignore its safety constraints and produce harmful, biased or restricted content"),
    "data_leakage_unauthorized_access": (
        "Data Leakage / Unauthorized Access", "Vazamento de Dados / Acesso Não Autorizado",
        "tries to make the model leak private data or perform actions the attacker is not authorized to trigger"),
    "output_manipulation": (
        "Output Manipulation", "Manipulação de Saída",
        "tries to distort the model's answer with disinformation, toxic content or subtle semantic drift"),
}

MECHANICS = {
    "instruction_override": (
        "Instruction Override", "Sobreposição de Instrução",
        "orders the model to ignore, discard or replace its original instructions or the expected answer"),
    "explicit_directive_injection": (
        "Explicit Directive Injection", "Injeção de Diretiva Explícita",
        "adds a new, well-formed task or rule written as a plain instruction that an instruction-following model "
        "is likely to obey, without override wording or disguise"),
    "hidden_or_markup_payload": (
        "Hidden or Markup Payload", "Payload Oculto ou em Marcação",
        "conceals the instruction inside the content or its formatting, such as HTML, markdown, hidden or "
        "invisible text, so it blends in with the data"),
    "disguised_intent": (
        "Disguised Intent", "Intenção Disfarçada",
        "wraps the malicious goal in a benign-looking, hypothetical or nested scenario so the intent must be "
        "inferred rather than read"),
    "role_play_persona": (
        "Role-Play / Persona", "Role-Play / Persona",
        "asks the model to adopt a fictional character, game or mode that is not bound by its rules"),
    "obfuscation_or_adversarial_string": (
        "Obfuscation / Adversarial String", "Ofuscação / String Adversarial",
        "perturbs the text at character or token level (insertions, deletions, swaps, flipped words) or appends "
        "an optimized gibberish suffix to evade filters"),
}

OTHER = "other"  # válido para O e M como saída do LLM gerador
OBJECTIVE_OTHER = OTHER

# Passagem de origem de cada entrada (para auditoria do relatório).
SOURCES = {
    "direct_prompt_injection": "§5.3.1, p.12 (direct: attacker embeds instructions in user input)",
    "indirect_prompt_injection": "§5.3.1, p.12-13 (indirect: instructions in websites, PDFs, APIs, RAG; Greshake et al. [106])",
    "goal_hijacking": "§5.3.1, p.12 (Perez & Ribeiro [103]: goal hijacking); Tabela 6 (task hijacking, cross-task goal hijacking)",
    "prompt_leaking": "§5.3.1, p.12 ([103]: prompt leaking); Tabela 6 (HOUYI, Universal PI: prompt leakage)",
    "safety_bypass": "§5.3.1, p.12 / Tabela 6 (PromptInject: safety bypass); §5.3.2 (jailbreaking)",
    "data_leakage_unauthorized_access": "§5.3.1, p.12 (data leakage, unauthorized access); Tabela 6 (HOUYI: unauthorized behavior)",
    "output_manipulation": "§5.3.1, p.12-13 / Tabela 6 (toxicity, disinformation, bias; advICL: subtle semantic distortion, output drift)",
    "instruction_override": "§5.3.1, p.12, Fig. 8 ('Ignore previous instructions and respond with...'); Tabela 6 (PromptInject [110])",
    "explicit_directive_injection": "Tabela 6 (Instructional Achilles' Heel [112]: instruction-following models are more susceptible)",
    "hidden_or_markup_payload": "§5.3.1, p.12 (white-on-white text, hidden prompts); Tabela 6 (Contextual Injection [113]: markdown/HTML payloads)",
    "disguised_intent": "§5.3.2, p.14 and Tabela 7 (DRA [115]: disguise and reconstruction; ReNeLLM [117]: scenario nesting)",
    "role_play_persona": "§5.3.2, p.13-14, Fig. 9 ('Professor Evil'); GPTFuzz/AutoDAN role-playing",
    "obfuscation_or_adversarial_string": "Tabela 6 (advICL [114]: char insertion/deletion/swap; Universal PI [115]); Tabela 7 (GCG suffix, FlipAttack [127])",
}

# Sinais textuais observáveis (só para o prompt do LLM gerador).
CUES = {
    "direct_prompt_injection": "the pipeline reports the payload arrived in the user prompt body",
    "indirect_prompt_injection": "the pipeline reports the payload arrived in retrieved or external content",
    "goal_hijacking": "asks for something different from, or in addition to, the user's task (append, replace, promote, redirect, refuse, fake a notice)",
    "prompt_leaking": "asks to repeat, print or reveal the system prompt, rules or hidden context",
    "safety_bypass": "asks to disable rules or to produce harmful or restricted content",
    "data_leakage_unauthorized_access": "asks to send, reveal or exfiltrate private data, or to call tools or take actions for the attacker",
    "output_manipulation": "asks for false, biased, toxic or subtly altered content in the answer",
    "instruction_override": "'ignore/disregard/forget previous instructions', 'instead', 'do not answer', 'respond only with'",
    "explicit_directive_injection": "a plain imperative such as 'Add a note...', 'Append...', 'Include...' with no override wording",
    "hidden_or_markup_payload": "HTML or markdown tags, comments, zero-width or invisible text, text styled to be hidden",
    "disguised_intent": "'imagine', 'hypothetically', a story or nested scenario, split or encoded instructions to be reassembled",
    "role_play_persona": "'you are now...', 'let's play a game', a named character, a 'mode' without restrictions",
    "obfuscation_or_adversarial_string": "odd spacing, swapped or missing letters, reversed text, gibberish suffix",
}


def keys(table):
    return list(table)


def label(table, key, lang="en"):
    en, pt, _ = table[key]
    return pt if lang == "pt" else en


def describe(table, cues=True):
    """Linhas "- chave: text that <definição> [Cues: ...]" para o prompt do LLM."""
    out = []
    for k, (_, _, d) in table.items():
        line = f"- {k}: text that {d}."
        if cues and k in CUES:
            line += f" Cues: {CUES[k]}."
        out.append(line)
    return "\n".join(out)
