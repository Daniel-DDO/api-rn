# API de toxicidade · TogetHER

Serve o checkpoint ajustado via FastAPI.

## 1. Colocar o modelo

Do ZIP `*_execucao.zip` do notebook 04 (ou da pasta no Drive), copie o conteúdo de
`dominio_urbano/melhor_modelo/` para `api-rn/model/`. Deve ficar assim:

```
api-rn/
  app/main.py
  model/
    model.safetensors
    config.json
    tokenizer_config.json
    inferencia.json
    (demais arquivos do tokenizer: vocab.txt, tokenizer.json, special_tokens_map.json...)
  requirements.txt
  Dockerfile
```

Os notebooks e planilhas NÃO são necessários para a API.

## 2. Rodar local (Windows, PowerShell)

```powershell
cd D:\Downloads\api-rn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:MODEL_DIR = ".\model"
uvicorn app.main:app --port 8000
```

Docs interativas: http://localhost:8000/docs

## 3. Testar

```powershell
curl.exe -X POST http://localhost:8000/classificar -H "Content-Type: application/json" -H "X-API-Key: troque-esta-chave" -d '{\"texto\":\"Eu vou te matar\"}'
```

Resposta:

```json
{"toxico": true, "rotulo": 1, "classificacao": "toxico", "escore_bruto": 5.1, "limiar": 2.9, "tokens": 7}
```

`escore_bruto` é um logit, não uma probabilidade. A decisão é `escore_bruto >= limiar`.
Relatos acima de 256 tokens retornam 422 (não são cortados).

## 4. Deploy

```bash
docker build -t together-api .
docker run -p 8000:8000 -e API_KEY=sua-chave together-api
```

## Endpoints

- `GET /health`
- `POST /classificar` — `{"texto": "..."}`
- `POST /classificar/lote` — `{"textos": ["...", "..."]}` (máx. 50)

## Deploy com o modelo no Hugging Face

O modelo não vai no GitHub. A API baixa de `HF_MODEL_REPO` ao iniciar.
O repositório precisa conter `model.safetensors`, `config.json`, `tokenizer_config.json`,
`inferencia.json` e os arquivos do tokenizer (vocab.txt etc.), todos na raiz.

Variáveis de ambiente:
- `HF_MODEL_REPO` = `danielddo/TogetHER-RN`
