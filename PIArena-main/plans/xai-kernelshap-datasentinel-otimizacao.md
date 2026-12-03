# Otimização do Kernel SHAP no DataSentinel (tempo por amostra)

Status: **implementado**, **não medido** (sem GPU na sessão que escreveu isto). Os números de ganho abaixo são estimativas; o run de verificação está no fim. Contexto do método: [`xai-kernelshap-datasentinel.md`](xai-kernelshap-datasentinel.md).

## O problema (run de referência)

Run `kernelshap_captum_datasentinel_latency_squad_v2_direct`: RTX A5000 (23,7 GB), `squad_v2` + `direct`, 5 amostras (4 bloqueadas e explicadas), `n_samples=auto`, uma geração do Mistral-7B por vez.

| Medida | Valor |
|---|---:|
| coalizões (chamadas ao detector) por amostra | 1.600 a 2.618 (média 2.019) |
| segundos por chamada (`xai_s` / chamadas) | 0,81 (0,81–0,82) |
| `xai_s` por amostra explicada | 1.285 a 2.147 s (média 1.630 s ≈ 27 min) |
| VRAM no XAI | 8,5 GB (9,1 GB na 1ª amostra) |
| VRAM no pico do run (ataque/defesa, com o Qwen e o juiz) | 16,06 GB |

O `squad_v2` tem 200 amostras; com ~80% bloqueadas (4 de 5, amostra pequena) seriam ~160 explicações × 27 min ≈ **72 h**.

Custo = `chamadas × s/chamada`. Há dois fatores a atacar: o número de chamadas (16 × palavras) e o tempo de cada uma (0,81 s para um prefill de ~250 tokens + 10 tokens gerados, um prompt por vez).

## O que foi escolhido

### 1. Coalizões em lote (menos s/chamada)

- `QLoraModel.batch_query(msgs, batch_size)` (`piarena/defenses/datasentinel/OpenPromptInjection/models/QLoraModel.py`): `generate` em lote com padding à esquerda e `attention_mask`. Mesmo prompt e mesmas configurações de `query` (guloso, 10 tokens novos, `repetition_penalty=1.2`). Os prompts são ordenados por tamanho para gastar pouco padding; a saída volta na ordem de entrada.
- Diferenças deliberadas em relação a `query`: (a) decodifica só os tokens gerados, em vez de decodificar prompt+geração e remover a string do prompt (dá o mesmo texto quando a remoção funciona, e a limpeza do eco `Repeat "DGDSGNH"` cobre o resto); (b) o id de padding é o `pad`/`unk` do tokenizer, nunca o `eos`, para que a `repetition_penalty` não penalize o logit de `eos` (os ids de padding entram no `input_ids`).
- `DataSentinelDetector.detect_verbose_batch(textos, batch_size)`: mesma decisão de `detect_verbose` (a lógica "chave sobrevive à limpeza do eco" foi extraída para `_flag_from_output`, usada só pelo caminho em lote). **A defesa continua usando `detect_verbose`**, então `detect_flag` e `detector_output` do run não mudam.
- `DetectorKernelExplainer(detect_batch_fn=...)`: `_score_many` junta os textos novos de cada avaliação do captum (cache por texto) e os manda juntos. `perturbations_per_eval` do captum passa a ser o tamanho do lote (`detector_batch_size`, padrão 32), porque é o número de coalizões que o captum entrega por chamada.
- Memória: o KV cache do Mistral-7B (GQA) é ~130 KB/token; para ~250–600 tokens por prompt, um lote de 32 usa ~2–3 GB. Com 8,5 GB no XAI e 23,7 GB na placa, há ~15 GB livres. Se faltar VRAM em contextos longos, baixar `DETECTOR_BATCH`.

### 2. Menos coalizões

- `N_SAMPLES=700` no script (era `auto` = `clip(16·palavras, 400, 3500)`, ~2.000). Com 111–179 palavras são 3,9 a 6,3 coalizões por palavra (abaixo de ~2 por palavra a regressão fica mal determinada).
- Do plano anterior (detector falso, M=131, AND de 2 palavras): erro nos gatilhos 0,107 com 400 coalizões, 0,036 com 1.000 e 0,033 com 2.096; com 400 os dois gatilhos ainda saíam no top-2 em 5/5 sementes. 700 fica entre 400 e 1.000. O erro cai ~1/√n, então 700 em vez de 2.000 aumenta o erro por um fator ~1,7. O detector real é mais ruidoso que o falso; ver o teste de estabilidade abaixo.

### Estimativa do ganho (não medido)

| | antes | depois |
|---|---:|---:|
| coalizões por amostra | ~2.000 | ~700 (÷2,9) |
| s por chamada | 0,81 | ~0,12–0,2 (÷4 a ÷7; na A5000 o prefill do lote passa a ser limitado por compute) |
| por amostra explicada | ~27 min | **~1,5–2,5 min** |
| `squad_v2` inteiro (~160 amostras) | ~72 h | **~4–7 h** |

Os dois fatores se multiplicam (2,9 × 4–7 ≈ 12–20×). O número real sai de `latency.txt` (`s por chamada`) do primeiro run.

## O que foi descartado (e por quê)

| Opção | Decisão |
|---|---|
| Processos em paralelo | **Inviável na A5000**: cada processo chega a 16 GB e dois somam mais que os 23,7 GB. Com lote a GPU já satura. Só vale com mais de uma GPU (`CUDA_VISIBLE_DEVICES`). |
| Janelas (localizar a janela do ataque e explicar só ela, com o resto do contexto fixo) | **Adiada.** ~3× no `squad_v2`; explicação passa a ser condicional ao resto do contexto. |
| Jogadores = sentenças | Não escolhida: perde a granularidade por palavra e a comparação com PromptGuard/PIGuard. |
| Reaproveitar o detector da defesa no XAI | Não feito: economizaria ~4,3 GB (hoje o XAI carrega uma 2ª cópia do 4-bit), mas mexe em `main.py`. |
| Parar a geração ao ver `DGDSGNH` | Ganho pequeno (só nas coalizões que saem limpas). |

## Riscos e como medir

1. **O lote pode mudar a decisão.** Padding e numérica 4-bit/bf16 podem mudar um token guloso aqui e ali, e aqui o texto gerado *é* a decisão. Medir com `scripts/check_datasentinel_batch.py` (GPU): gera variações por remoção de palavras de contextos reais, roda o detector um a um e em lote, e imprime tempo, taxa de flags diferentes e textos diferentes. Se a taxa de flags diferentes for relevante, baixar `DETECTOR_BATCH`/usar o caminho um a um (`detector_batch_size: 1`).
   - O teste em CPU (`tests/test_xai_kernelshap_detector.py::test_batch_query_matches_one_by_one`) mostra que o código de padding é equivalente a lote de 1 num modelo pequeno em fp32; **não** prova nada sobre o Mistral 4-bit.
2. **700 coalizões podem ser ruído demais** nas amostras em que o jogo já é quase constante (como as amostras 0 e 2 do run de referência, cuja soma de valores deu 0 em vez de 1). Verificar em 1–2 amostras já explicadas: rodar com `N_SAMPLES=700` e `N_SAMPLES=auto`, e comparar o top-5 de palavras e a correlação de ranking (Spearman). Se divergirem, subir `N_SAMPLES` (1000).
3. Os valores de uma run com 700 não são idênticos aos do run de referência (outro número de coalizões; o sorteio muda com `n_samples`). Comparar rankings, não valores exatos.
4. `n_detector_calls` passa a ser ≤ 702 (700 + texto completo + texto vazio, menos repetições); `timing.xai_s / n_detector_calls` já inclui o efeito do lote (s por chamada *efetivo*).

## Como rodar

```bash
cd PIArena-main
# validação do lote (opcional, GPU): usa um result.json de um run anterior
python scripts/check_datasentinel_batch.py --result results/evaluation_results/<run>/<arquivo>.json --n-texts 120 --batch-size 32
# run completo do squad_v2 (700 coalizões, lote 32, escala de cor 0.3)
bash scripts/run_kernelshap_captum_datasentinel_squad_v2_direct_latency.sh
# retomar uma run interrompida sem apagar o que já foi feito
FRESH=0 bash scripts/run_kernelshap_captum_datasentinel_squad_v2_direct_latency.sh
```

Variáveis: `LIMIT` (vazio = todas), `N_SAMPLES` (700), `DETECTOR_BATCH` (32), `SALIENCY_CMAX` (0.3), `FRESH` (1).
