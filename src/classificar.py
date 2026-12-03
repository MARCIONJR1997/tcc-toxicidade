"""
Aplica um modelo já treinado a qualquer arquivo de mensagens.

Usa o modelo V2 salvo pelo experimento (pasta modelo_v2_fold0), os limiares
da V3 e os parâmetros das regras da V4 escolhidos para o mesmo fold
(parametros_por_fold.csv). Se o arquivo tiver rótulos (0/1/2 ou com --mapa),
calcula também as métricas de cada versão.

Exemplo:
  python src/classificar.py --modelo experimento/modelo_v2_fold0 \\
      --parametros experimento/resultados/parametros_por_fold.csv \\
      --entrada minha_base.csv --col-texto mensagem --col-rotulo classe \\
      --mapa '{"normal": 0, "insulto": 1, "odio": 2}' --saida predicoes.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import NOMES_CLASSES
from contexto import aplicar_regras, carregar_lexico, menciona_grupo
from fontes import _ler_arquivo
from limiar import decidir
from preprocessamento import normalizar


def probabilidades(caminho_modelo, textos, max_len=128, lote=64):
    tok = AutoTokenizer.from_pretrained(caminho_modelo)
    modelo = AutoModelForSequenceClassification.from_pretrained(caminho_modelo).eval()
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo.to(disp)
    saida = []
    with torch.no_grad():
        for i in range(0, len(textos), lote):
            enc = tok(textos[i:i + lote], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(disp)
            saida.append(torch.softmax(modelo(**enc).logits, -1).cpu().numpy())
    return np.concatenate(saida) if saida else np.zeros((0, 3))


def classificar(df, col_texto, caminho_modelo, params, col_conversa=None, col_turno=None,
                lexico=None, janela=3, max_len=128):
    textos = [normalizar(t) for t in df[col_texto].astype(str)]
    P = probabilidades(caminho_modelo, textos, max_len)
    sub = pd.DataFrame({
        "conv_id": df[col_conversa].astype(str).values if col_conversa else None,
        "turn_idx": (df[col_turno].values if col_turno
                     else (df.groupby(col_conversa).cumcount().values if col_conversa
                           else np.arange(len(df)))),
    })
    rx = carregar_lexico(lexico) if lexico else carregar_lexico()
    grupo = menciona_grupo(textos, rx)
    pred_v3 = decidir(P, params["t_odio"], params["t_ofen"])
    pred_v4, p_v4, _ = aplicar_regras(sub, P, params["t_odio"], params["t_ofen"], params["alpha"],
                                      params["beta"], params["gamma"], janela, grupo)
    out = df.copy()
    out["pred_v2"] = P.argmax(1)
    out["pred_v3"] = pred_v3
    out["pred_v4"] = pred_v4
    for c, nome in enumerate(NOMES_CLASSES):
        out[f"p_{nome}"] = P[:, c].round(4)
    out["menciona_grupo"] = grupo
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, help="pasta do modelo (ex.: modelo_v2_fold0)")
    ap.add_argument("--parametros", help="parametros_por_fold.csv; sem ele, usa só a V2")
    ap.add_argument("--fold", type=int, default=0, help="linha de parametros_por_fold.csv")
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--col-texto", default="text")
    ap.add_argument("--col-rotulo", default=None)
    ap.add_argument("--mapa", default=None, help='JSON rótulo original -> 0/1/2')
    ap.add_argument("--col-conversa", default=None)
    ap.add_argument("--col-turno", default=None)
    ap.add_argument("--lexico", default=None, help="léxico de grupos (padrão: lexicos/grupos_protegidos.txt)")
    ap.add_argument("--sep", default=None)
    ap.add_argument("--saida", default="predicoes.csv")
    a = ap.parse_args()

    df = _ler_arquivo(Path(a.entrada), a.sep)
    df = df[df[a.col_texto].notna()].reset_index(drop=True)
    if a.parametros:
        linha = pd.read_csv(a.parametros)
        linha = linha[linha["fold"] == a.fold].iloc[0]
        params = {k: float(linha[k]) for k in ["t_odio", "t_ofen", "alpha", "beta", "gamma"]}
    else:   # sem ajuste: V3 e V4 ficam iguais à V2
        params = {"t_odio": float("nan"), "t_ofen": float("nan"), "alpha": 1.0, "beta": 1.01, "gamma": 1.0}

    out = classificar(df, a.col_texto, a.modelo, params, a.col_conversa, a.col_turno, a.lexico)
    out.to_csv(a.saida, index=False)
    print(f"{len(out)} mensagens classificadas -> {a.saida}")

    if a.col_rotulo:
        y = out[a.col_rotulo]
        if a.mapa:
            mapa = {str(k).strip().lower(): int(v) for k, v in json.loads(a.mapa).items()}
            y = y.astype(str).str.strip().str.lower().map(mapa)
        y = pd.to_numeric(y, errors="coerce")
        ok = y.isin([0, 1, 2]).values
        y = y[ok].astype(int).values
        presentes = sorted(set(y))
        for v in ["pred_v2", "pred_v3", "pred_v4"]:
            p = out[v].values[ok]
            print(f"\n== {v[-2:].upper()} ==  F1 macro: "
                  f"{f1_score(y, p, average='macro', labels=presentes, zero_division=0):.3f}")
            print(classification_report(y, p, labels=[0, 1, 2], target_names=NOMES_CLASSES,
                                        zero_division=0, digits=3))
            print("Matriz de confusão (linhas = real, colunas = predito):")
            print(confusion_matrix(y, p, labels=[0, 1, 2]))


if __name__ == "__main__":
    main()
