"""API de classificação de toxicidade do TogetHER (BERTimbau ou Detoxify ajustado, V5)."""
import hmac
import json
import math
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "")  # ex.: danielddo/TogetHER-RN
HF_TOKEN = os.environ.get("HF_TOKEN") or None  # só para repositório privado
HF_REVISION = os.environ.get("HF_REVISION") or None  # commit/tag para fixar a versão


def resolve_model_dir() -> Path:
    """Baixa do Hugging Face se HF_MODEL_REPO estiver definido; senão usa MODEL_DIR local."""
    if HF_MODEL_REPO:
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(repo_id=HF_MODEL_REPO, token=HF_TOKEN, revision=HF_REVISION)
        ).resolve()
    return Path(os.environ.get("MODEL_DIR", "./model")).resolve()


API_KEY = os.environ.get("API_KEY", "")  # vazio = sem autenticação
MAX_BATCH = int(os.environ.get("MAX_BATCH", "50"))

STATE: dict = {}
LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    MODEL_DIR = resolve_model_dir()
    info_path = MODEL_DIR / "inferencia.json"
    if not info_path.is_file():
        raise RuntimeError(
            f"inferencia.json não encontrado em {MODEL_DIR}. "
            "Aponte MODEL_DIR para a pasta dominio_urbano/melhor_modelo."
        )
    info = json.loads(info_path.read_text(encoding="utf-8-sig"))
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True,
        use_fast=(MODEL_DIR / "tokenizer.json").is_file(),
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True
    )
    index = info["toxicity_output_index"]
    if not 0 <= index < model.config.num_labels:
        raise RuntimeError("Índice de toxicidade incompatível com o modelo.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval().requires_grad_(False)
    STATE.update(
        model=model, tokenizer=tokenizer, device=device, index=index,
        threshold=float(info["threshold"]), max_length=int(info["max_length"]),
        nome=info["modelo"], protocolo=info.get("protocolo"),
    )
    yield
    STATE.clear()


app = FastAPI(title="TogetHER · API de toxicidade", version="1.0.0", lifespan=lifespan)


def check_key(x_api_key: str = Header(default="")):
    if API_KEY and not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Chave de API inválida.")


class Relato(BaseModel):
    texto: str = Field(..., min_length=1)


class Lote(BaseModel):
    textos: list[str] = Field(..., min_length=1)


def classificar(texto: str) -> dict:
    if not texto.strip():
        raise HTTPException(status_code=422, detail="O relato está vazio.")
    tok, model, device = STATE["tokenizer"], STATE["model"], STATE["device"]
    # Não truncar: relato acima do limite é rejeitado, como no treinamento/avaliação.
    feats = tok(texto, truncation=False, return_tensors="pt")
    n = feats["input_ids"].shape[1]
    if n > STATE["max_length"]:
        raise HTTPException(
            status_code=422,
            detail=f"O relato tem {n} tokens; o limite é {STATE['max_length']}.",
        )
    feats = {k: v.to(device) for k, v in feats.items()}
    with LOCK, torch.inference_mode():
        score = model(**feats).logits[0, STATE["index"]].float().item()
    if not math.isfinite(score):
        raise HTTPException(status_code=500, detail="Escore não finito.")
    toxico = score >= STATE["threshold"]
    return {
        "toxico": toxico,
        "rotulo": int(toxico),
        "classificacao": "toxico" if toxico else "nao_toxico",
        "escore_bruto": score,  # logit; não é probabilidade
        "limiar": STATE["threshold"],
        "tokens": n,
    }


@app.get("/health")
def health():
    return {"status": "ok", "modelo": STATE.get("nome"), "dispositivo": str(STATE.get("device"))}


@app.post("/classificar", dependencies=[Depends(check_key)])
def classificar_relato(corpo: Relato):
    return classificar(corpo.texto)


@app.post("/classificar/lote", dependencies=[Depends(check_key)])
def classificar_lote(corpo: Lote):
    if len(corpo.textos) > MAX_BATCH:
        raise HTTPException(status_code=422, detail=f"Máximo de {MAX_BATCH} relatos por requisição.")
    return {"resultados": [classificar(t) for t in corpo.textos]}
