"""
Protótipo de demonstração (Gradio): classifica uma mensagem com o modelo V2 do
fold 0, aplica os limiares (V3) e as regras (V4) escolhidos para esse fold e
mostra as probabilidades de cada etapa. É uma demonstração, não uma avaliação:
os números do trabalho vêm da validação cruzada.
"""
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import Config, NOMES_CLASSES
from contexto import aplicar_regras, carregar_lexico, menciona_grupo
from limiar import decidir
from preprocessamento import normalizar


def criar_app(cfg: Config):
    import gradio as gr
    caminho = cfg.base_dir / "modelo_v2_fold0"
    tok = AutoTokenizer.from_pretrained(caminho)
    modelo = AutoModelForSequenceClassification.from_pretrained(caminho).eval()
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo.to(disp)
    p = pd.read_csv(cfg.out_dir / "parametros_por_fold.csv").iloc[0]
    rx = carregar_lexico()

    def probs(textos):
        enc = tok([normalizar(t) for t in textos], truncation=True, max_length=cfg.max_len,
                  padding=True, return_tensors="pt").to(disp)
        with torch.no_grad():
            return torch.softmax(modelo(**enc).logits, -1).cpu().numpy()

    def classificar(historico, mensagem):
        anteriores = [l for l in (historico or "").splitlines() if l.strip()]
        textos = anteriores + [mensagem]
        P = probs(textos)
        sub = pd.DataFrame({"conv_id": "demo" if anteriores else None,
                            "turn_idx": np.arange(len(textos))})
        grupo = menciona_grupo([normalizar(t) for t in textos], rx)
        v4, p4, _ = aplicar_regras(sub, P, p.t_odio, p.t_ofen, p.alpha, p.beta, p.gamma,
                                   cfg.janela_contexto, grupo)
        i = len(textos) - 1
        return {
            "V2 (argmax)": NOMES_CLASSES[int(P[i].argmax())],
            "V3 (limiares)": NOMES_CLASSES[int(decidir(P[i:i + 1], p.t_odio, p.t_ofen)[0])],
            "V4 (regras)": NOMES_CLASSES[int(v4[i])],
            "probabilidades V2": dict(zip(NOMES_CLASSES, np.round(P[i], 3).tolist())),
            "probabilidades V4": dict(zip(NOMES_CLASSES, np.round(p4[i], 3).tolist())),
            "menciona grupo protegido": bool(grupo[i]),
        }

    return gr.Interface(
        fn=classificar,
        inputs=[gr.Textbox(lines=4, label="Mensagens anteriores (uma por linha, opcional)"),
                gr.Textbox(label="Mensagem a classificar")],
        outputs=gr.JSON(label="Resultado"),
        title="Detecção de toxicidade em chat de jogos (protótipo do TCC)")
