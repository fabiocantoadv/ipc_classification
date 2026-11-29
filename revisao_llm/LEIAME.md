# Revisão da classificação IPC por LLM

Teste: depois do preditor (classificador hierárquico), uma LLM com acesso à IPC 2026.01 completa
(1) reordena as subclasses e os grupos principais sugeridos e (2) recomenda os subgrupos.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `montar_ipc_sqlite.py` | monta `ipc_20260101.sqlite` a partir dos XML do esquema da OMPI (EN) e do INPI (PT) |
| `ipc_db.py` | consulta ao banco: normalização de códigos, títulos, caminho hierárquico, notas, árvore em pontos, busca FTS5 |
| `candidatos.py` | etapa 0: top 10 grupos e top 5 subclasses do preditor para cada pedido de uma partição da Amostra 1 |
| `revisar.py` | etapas 1 e 2 com a LLM (API compatível com a da OpenAI); grava um JSONL por pedido e retoma de onde parou |
| `avaliar.py` | preditor × preditor + LLM nos mesmos pedidos (Hit@k, bootstrap pareado) e acerto dos subgrupos |

## Banco da IPC

- 655 subclasses, 7.668 grupos principais, 71.682 subgrupos, 1.006 notas, 589 títulos-guia (edição 20260101).
- Títulos em inglês e português, remissões, nível de pontos, pai, e o **caminho** do grupo principal até o
  subgrupo (o título de um subgrupo só faz sentido junto com os títulos acima).
- O `.sqlite` (≈136 MB) não vai para o git; gerar com:
  ```bash
  python revisao_llm/montar_ipc_sqlite.py --en EN_ipc_scheme_20260101.xml --pt PT_ipc_scheme_20260101.xml
  ```
- **Atenção:** 21 grupos e 2 subclasses do universo do classificador não existem mais na 2026.01 (toda a H01L,
  hoje H10; F24J; grupos antigos de B01F; G06K 9/00; H04L 29/00; G06F 19/00, entre outros), e cerca de 1% das IPC
  da Amostra 1 usa códigos que saíram da classificação. Esses candidatos aparecem para a LLM marcados como
  inexistentes, e o `avaliar.py` conta à parte os pedidos com IPC verdadeira obsoleta.

## Etapas

1. **Etapa 1** — o pedido (título, resumo, até 8.000 caracteres de reivindicações) + 5 subclasses candidatas
   (título, remissões e notas) + 10 grupos candidatos (título e remissões). A LLM reordena todos; só pode usar os
   candidatos. Códigos fora da lista são descartados e os que faltarem vão para o fim, na ordem do preditor.
2. **Etapa 2** — as árvores de subgrupos dos 3 primeiros grupos da etapa 1 (completas até 150 linhas; nos grupos
   maiores, os níveis mais altos + os subgrupos achados por busca textual, com os ancestrais). A LLM indica até 5
   símbolos; só valem códigos que aparecem nas árvores mostradas.

### Chamada ao LLM — mesmo padrão do `patenteia_search` (pi-homol)

O cliente reproduz o `semantic_api/exame_tecnico.py` (Exame técnico, Assistente de busca e RAG):
- `POST {QUERY_BUILDER_LLM_BASE_URL}/v1/chat/completions`, modelo `ibict-llm`, chave opcional (`EXAME_LLM_API_KEY`);
  lê as mesmas variáveis do `semantic_api/.env` (`EXAME_LLM_*`, `QUERY_BUILDER_LLM_*`, `LLM_*`);
- **sem proxies do ambiente** (o cluster do Ibict está na rede institucional; `session.trust_env = False`);
- `temperature` 0,2, `chat_template_kwargs.enable_thinking = False` (o Qwen responde direto), timeout de 300 s;
- `response_format: json_object`; em **HTTP 400**, nova tentativa sem `response_format` e depois com o
  **contexto reduzido** (o gateway recusa payloads perto do limite);
- leitura do JSON como o `_parse_llm_json_response` (tira cercas e `<think>`, decodifica o 1º objeto);
- prompt limitado a **20 mil caracteres** (`EXAME_INPUT_MAX_CHARS`) e reivindicações a 6 mil (`EXAME_DOC_MAX_CHARS`):
  na etapa 2, o espaço que sobra é dividido entre as árvores, que são encurtadas até caber.

`--pensar` liga o raciocínio; `--formato-json json_schema` pede saída com esquema (vLLM/SGLang).

## Como rodar

```bash
# 0. candidatos do classificador de PRODUÇÃO do pi-homol (Gemma 2 TAC v1+v2), no teste da Amostra 1
#    (vetores do Drive: Embeddings/Amostra_1/EmbeddingGemma_2_a1/{TA,Claims}/*.tar.zst, extraídos com tar --zstd -xf)
python revisao_llm/candidatos.py --ta TA --c Claims \
  --pi-homol ~/Downloads/patenteia_search_ref/semantic_api/ipc_models \
  --particao test --saida revisao_llm/saida/candidatos_gemma2_pihomol_test.jsonl

# 0b. alternativa: candidatos do Qwen 8B (média TA+C, v1+v2)
python revisao_llm/candidatos.py \
  --ta Embeddings/Amostra_1/Qwen_8B_a1/8B_TA --c Embeddings/Amostra_1/Qwen_8B_a1/8B_C \
  --modelo consulta_gemma/qwen8b/modelos/modelo_qwen8b_media_v1v2.npz \
  --particao test --saida revisao_llm/saida/candidatos_qwen8b_test.jsonl

# 1. conexão com o LLM do Ibict (VPN): lista os modelos servidos e faz uma chamada mínima
python revisao_llm/revisar.py --testar

# 2. revisão de 100 pedidos sorteados do teste
python revisao_llm/revisar.py --candidatos revisao_llm/saida/candidatos_qwen8b_test.jsonl \
  --textos patentes_xml_embeddings_ipc.csv --n 100 --saida revisao_llm/saida/revisao_ibict.jsonl

# 3. avaliação
python revisao_llm/avaliar.py --revisao revisao_llm/saida/revisao_ibict.jsonl
```

Servidor: por padrão `QUERY_BUILDER_LLM_BASE_URL` do ambiente ou `http://172.16.115.61:8001` (LLM do Ibict, VPN);
outro com `--url` e `--modelo`. Para reaproveitar o `.env` do pi-homol: `set -a; source semantic_api/.env; set +a`.

Métricas: subclasse@1/3 e grupo@1/3/5 antes e depois da LLM (o teto da etapa 1 é o grupo@10 do preditor);
símbolo@1/3 exato e "na linha" (ancestral ou descendente de uma IPC verdadeira no mesmo grupo).
