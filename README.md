# API de toxicidade · TogetHER

```
Álvaro Ribeiro
Daniel Dionísio

Disciplina de Redes Neurais 2026.2 - UFRPE
```

API de inferência que classifica a toxicidade de relatos em português antes da publicação no mapa do **TogetHER**, aplicativo de segurança urbana voltado a mulheres.

O modelo usado é o **BERTimbau V4**, ajustado (*fine-tuning*) em uma base própria de relatos de segurança urbana. A API recebe o texto do relato, calcula o escore do modelo e compara com um limiar validado. O resultado diz se o relato é tóxico (`1`) ou não tóxico (`0`). A API foi pensada para ser privada e chamada pelo backend (Spring Boot) no fluxo de relatos.

> **Status:** modelo em homologação. A validação em modo sombra, que observa as classificações sem bloquear nada, vem antes de ativar o bloqueio automático.

## Estrutura do repositório

```
.
├── app/
│   └── main.py        # API FastAPI: carrega o modelo e expõe os endpoints
└── notebooks/         # Notebooks do desenvolvimento do modelo (01 a 07)
```

- **`/app`**: contém o `main.py`, que define os endpoints, carrega o modelo na inicialização e executa a classificação.
- **`/notebooks`**: contém os notebooks usados no desenvolvimento, da exploração inicial ao treino, à avaliação e à explicabilidade.

| Notebook | Conteúdo |
|---|---|
| `01_primeiro_experimento` | Primeiro teste dos modelos originais em exemplos sintéticos |
| `02_preparacao_dos_dados` | Preparação do ToLD-Br e da base própria |
| `03_expansao_e_divisoes` | Expansão da base e divisões treino/validação/teste |
| `04_finetuning_colab_V5` | Fine-tuning no Colab |
| `05_avaliacao_final_colab_V5` | Comparação BERTimbau × Detoxify e testes estatísticos |
| `06_demonstracao_e_expansao_colab_V5` | Demonstração, regressão manual e explicabilidade (XAI) |
| `07_avaliacao_comparativa_v4_v5` | Comparação lado a lado entre V4 e V5 |

## Como funciona

1. Na inicialização, a API carrega o modelo, o tokenizador e o arquivo `inferencia.json`, que traz o limiar, o índice da saída de toxicidade e o limite de tokens.
2. Cada relato é tokenizado. Se passar do limite de tokens, a API retorna erro `422`.
3. O logit de toxicidade é comparado com o limiar. A regra é `logit >= limiar`.
4. O modelo roda na GPU, se houver, ou na CPU. As inferências são serializadas por um *lock*.

Parâmetros do artefato de homologação (`bertimbau_20261125_013301`):

- **Limiar:** `2.9390108585357666` (no logit)
- **Limite:** 256 tokens

## Instalação

```bash
pip install fastapi uvicorn pydantic torch transformers huggingface_hub safetensors
```

## Configuração

O modelo pode vir de uma pasta local ou do Hugging Face.

| Variável | Descrição | Padrão |
|---|---|---|
| `MODEL_DIR` | Pasta local com o modelo (`inferencia.json`, pesos em `safetensors` e tokenizador) | `./model` |
| `HF_MODEL_REPO` | Repositório no Hugging Face. Se definido, tem prioridade sobre `MODEL_DIR` | vazio |
| `HF_TOKEN` | Token de acesso, se o repositório for privado | vazio |
| `HF_REVISION` | Branch, tag ou commit do repositório | vazio |
| `API_KEY` | Chave exigida no header `X-API-Key`. Se vazia, a autenticação fica **desativada** | vazio |
| `MAX_BATCH` | Máximo de relatos por requisição em lote | `50` |

## Execução

```bash
# Modelo local
export MODEL_DIR=./model
export API_KEY=sua-chave-secreta
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Modelo no Hugging Face
export HF_MODEL_REPO=usuario/nome-do-modelo
export HF_TOKEN=hf_...
export API_KEY=sua-chave-secreta
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

A documentação interativa (Swagger) fica em `http://localhost:8000/docs`.

## Endpoints

### `GET /health`

Verifica se a API está no ar e mostra o modelo carregado e o dispositivo (CPU ou GPU).

### `POST /classificar`

Classifica um relato. Exige o header `X-API-Key` quando `API_KEY` está definida.

```bash
curl -X POST http://localhost:8000/classificar \
  -H "Content-Type: application/json" \
  -H "X-API-Key: sua-chave-secreta" \
  -d '{"texto": "Assaltaram um rapaz aqui na esquina."}'
```

Resposta:

```json
{
  "toxico": false,
  "rotulo": 0,
  "classificacao": "nao_toxico",
  "escore_bruto": -3.21,
  "limiar": 2.9390108585357666,
  "tokens": 12
}
```

Os valores de `escore_bruto` e `tokens` acima são ilustrativos.

### `POST /classificar/lote`

Classifica vários relatos em uma única chamada, até `MAX_BATCH`.

```bash
curl -X POST http://localhost:8000/classificar/lote \
  -H "Content-Type: application/json" \
  -H "X-API-Key: sua-chave-secreta" \
  -d '{"textos": ["Relato 1", "Relato 2"]}'
```

Resposta: `{"resultados": [ ... ]}`, com um objeto no mesmo formato do endpoint anterior para cada texto, na mesma ordem. Se um dos textos for inválido, a requisição inteira falha.

## Códigos de erro

| Código | Motivo |
|---|---|
| `401` | Chave de API inválida |
| `422` | Relato vazio, acima do limite de tokens ou lote maior que `MAX_BATCH` |
| `500` | Escore não finito retornado pelo modelo |

## Limitações

- A base de treino é majoritariamente sintética, e a generalização ao uso real ainda precisa ser medida.
- Os limites aceitáveis de relatos legítimos bloqueados e de tóxicos liberados devem ser definidos antes de ativar o bloqueio.
- O modelo não detecta textos sem sentido. Isso ficou como melhoria futura.
