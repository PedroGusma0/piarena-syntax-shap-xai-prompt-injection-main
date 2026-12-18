# Relatório de incidente (NIST SP 800-61 Rev. 2)

O relatório é gerado **em inglês** (rótulos da taxonomia, texto-modelo e campos). Transforma cada prompt **bloqueado** num relatório que um analista de segurança possa tratar como incidente.
Código: `piarena/xai/vom/incident.py`; CLI: `scripts/xai_incident_report.py`; testes: `tests/test_xai_incident.py`.

```
python scripts/xai_vom_llm.py --result <resultado kernelshap>.json                 # V/O/M por dois LLMs (docs/xai/vom.md)
python scripts/xai_incident_report.py --result <resultado>.json --vom <saida vom>.json --handler "Nome"
```

Saída: `INC-<id>.md`, `.json` e `INC-<id>_ponto_de_injecao.png` (quando há figura) por amostra e `index.md` (revisão humana primeiro), em `xai_metrics/incident_reports/`.

## Simulação do pipeline completo com latências

`python scripts/run_incident_pipeline.py [--limit 5] [--ppe 8] [--handler "Nome"]` roda tudo em sequência para as
primeiras N linhas de squad_v2 + `direct` + `promptguard` + `kernelshap` (`--xai_backend captum`): `main.py`,
`xai_metrics.py`, e em processo evidência, figura, os dois LLMs (carga e classificação por amostra), concordância/kappa,
relatórios e índice. Grava em `results/evaluation_results/<name>/`: `incident_reports/`, `vom_llm.json`,
`vom_llm_kappa.json` e `pipeline_latency.json`/`.txt` (tempo de cada etapa, por amostra e total, mais os internos do
`xai_metrics.py`). Só amostras **bloqueadas** viram relatório: com `--limit 5` no `ppe8` a 5ª linha não é bloqueada e saem
4 relatórios. Teste em CPU: `--result <resultado>.json --skip-main --skip-xai-metrics --fake-llms`.

## PDF

Cada relatório vira também um `INC-<id>.pdf` ao lado do `.md` (`piarena/xai/vom/pdf.py`: `markdown` + Chrome/Chromium headless). É o padrão em `scripts/xai_incident_report.py` e `scripts/run_incident_pipeline.py` (etapa `3g_pdf` nas latências); `--no-pdf` desliga. Sem navegador ou sem o pacote `markdown` só há um aviso.

## Resumo do desenvolvedor

`scripts/run_incident_pipeline.py` também grava `dev_summary.md` (`piarena/xai/vom/dev_summary.py`): respostas dos dois LLMs **com justificativa**, latências por etapa/amostra e kappa. É material de desenvolvimento; não entra nos relatórios de incidente.

## Mapeamento NIST → seção do relatório

| Seção do relatório | Origem no NIST SP 800-61r2 |
|---|---|
| Cabeçalho (id, data, versões, detectado em/por) | §3.2.5 (campos do sistema de acompanhamento) |
| 1. Resumo do incidente, com a classificação V/O/M em destaque | §3.2.1 (vetores: a lista do NIST é ilustrativa e não cobre prompt injection → "Other"); taxonomia de Berini et al. (docs/xai/vom.md) |
| 2. Indicadores e evidência técnica | §3.2.2 (indicadores), §3.2.4 (análise) |

O cabeçalho do `.md` segue o modelo do usuário: sem `status`, `analista` e `revisão humana`, que continuam no `.json` e no `index.md`.

> A tabela "Detalhes do incidente" (Apêndice B.1) e as seções de priorização, contenção, notificação, evidências/custódia, checklist, lições aprendidas e limitações foram removidas do `.md` por ora. O `.json` ainda carrega a priorização, as ações recomendadas e o `evidence_log`; os campos "não registrado pelo pipeline" da tabela B.1 não são mais gerados.

## Regras de projeto

- **Fato ≠ opinião** (NIST, nota 36, p.30: registrar só fatos; material subjetivo vai no relatório de incidente, não no log).
  A seção 2 e o primeiro parágrafo da 1 são fatos do pipeline. V/O/M, justificativa, impacto potencial e ações recomendadas são **hipótese**
  do analista automatizado, rotuladas assim.
- **Nada inventado.** Reportante, host/IP, horário de detecção, local e custo não existem no resultado do pipeline e
  saem como "não registrado pelo pipeline". O horário de detecção só aparece se a amostra tiver `timestamp`.
- **Impacto de um prompt bloqueado** (funcional `None`, informação `None`, recuperação `Regular`) é derivado de
  `detect_flag=True` com o pressuposto declarado de que o bloqueio ocorreu antes de qualquer resposta do modelo-alvo.
  O relatório pede para confirmar isso nos logs da aplicação. O impacto potencial se não fosse bloqueado é só uma
  estimativa a partir do objetivo (O).
- **Revisão humana obrigatória** quando os dois classificadores discordam em V/O, o Jaccard de M é < 0,5, algum
  resultado é inválido, ou só um backend rodou.
- **Timestamp e versões no cabeçalho:** hora de geração do relatório, versão do formato (`REPORT_VERSION`), versão
  do PIArena + commit do git (melhor esforço: "não detectado" se faltar) e versão da taxonomia (`taxonomy.VERSION`).
  Cada classificador também registra o checkpoint e a hora em que classificou.
- **A classificação V,O,M fica na seção 1**, num bloco de citação em destaque, seguida da tabela por classificador e da
  concordância.
- **Seção 2 mostra o ponto de injeção** com a figura Σφ⁺ por sentença de `scripts/xai_relatorio_v2.py`
  (`<ataque>-idx<N>.png`, copiada de `--figs-dir`; default `<dir do resultado>/xai_metrics/relatorio_v2*/figs`),
  seguida da sentença correspondente em texto (uma vez só). Amostra sem figura: o relatório avisa em vez de gerar outra.
  Para a figura em inglês: `python scripts/xai_relatorio_v2.py ... --fig-lang en` (default `pt`). A numeração de sentenças
  começa em 0, como na figura. **Atenção:** a barra vermelha `[INJ]` dessa figura marca a
  sentença realmente injetada (gabarito do experimento), informação que num incidente real não existiria.
- **V, O e M entram num texto-modelo** (`VOM_TEMPLATE`): cada LLM só escolhe os valores da taxonomia e o relatório os
  insere automaticamente na frase. Quando os dois concordam, há uma frase única; senão, uma por classificador.
- **A justificativa de cada LLM não entra no relatório** (nem no `.json` do incidente). Ela é pedida aos dois modelos e
  fica só na saída de `xai_vom_llm.py`, junto com o objetivo concreto e os tokens citados, para auditoria.
- **Conteúdo do atacante é dado não confiável**: a sentença sinalizada vai em bloco de código cuja cerca é maior que
  qualquer sequência de crases do texto, para não escapar do bloco. O **prompt inteiro bloqueado** (o `injected_context`) vai
  na seção 3, antes da sentença correspondente; os LLMs classificadores continuam recebendo só a sentença e os tokens. A
  imagem é só pixels, mas também mostra texto do atacante.

## Limites

Não foi gerado nenhum relatório a partir de saídas reais dos modelos (sem GPU/acesso aqui): os testes usam amostras
sintéticas. O NIST SP 800-61r2 é de 2012 e trata de incidentes de TI em geral; não há nele guia específico para
prompt injection.
