"""
Explicabilidade com LIME na análise de erros (Siddiqui et al., 2024).

Usa o modelo V2 do fold 0 e explica, para uma amostra de mensagens do teste
desse fold, quais palavras mais pesaram na probabilidade da classe predita.
Gera:
  lime_exemplos.csv  palavras e pesos por mensagem (para o quadro de erros)
  tab_lime.tex       palavras com maior peso para "ódio" nos falsos
                     positivos de ódio e nos acertos de ódio (peso médio)
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import Config, NOMES_CLASSES
from preprocessamento import normalizar


def _preditor(cfg, caminho):
    tok = AutoTokenizer.from_pretrained(caminho)
    mod = AutoModelForSequenceClassification.from_pretrained(caminho).eval()
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    mod.to(disp)

    def prever(textos):
        saidas = []
        for i in range(0, len(textos), 64):
            enc = tok(list(textos[i:i + 64]), truncation=True, max_length=cfg.max_len,
                      padding=True, return_tensors="pt").to(disp)
            with torch.no_grad():
                saidas.append(torch.softmax(mod(**enc).logits, -1).cpu().numpy())
        return np.concatenate(saidas)
    return prever


def explicar_erros(cfg: Config, n_por_grupo: int = 40, n_amostras_lime: int = 500,
                   n_palavras: int = 8):
    from lime.lime_text import LimeTextExplainer
    oof = pd.read_parquet(cfg.out_dir / "predicoes_oof.parquet")
    f0 = oof[oof.fold == 0].copy()           # o modelo salvo é o do fold 0
    grupos = {
        "falso_odio": f0[(f0.pred_v2 == 2) & (f0.y != 2)],
        "odio_perdido": f0[(f0.pred_v2 != 2) & (f0.y == 2)],
        "odio_correto": f0[(f0.pred_v2 == 2) & (f0.y == 2)],
    }
    prever = _preditor(cfg, cfg.base_dir / "modelo_v2_fold0")
    exp = LimeTextExplainer(class_names=NOMES_CLASSES, random_state=cfg.seed)
    linhas = []
    for nome, g in grupos.items():
        g = g.sample(n=min(n_por_grupo, len(g)), random_state=cfg.seed)
        for _, r in g.iterrows():
            texto = normalizar(r.text)
            if not texto.strip():
                continue
            e = exp.explain_instance(texto, prever, labels=(2, int(r.pred_v2)),
                                     num_features=n_palavras, num_samples=n_amostras_lime)
            linhas.append({"grupo": nome, "source": r.source, "text": r.text, "y": r.y,
                           "pred_v2": r.pred_v2,
                           "pesos_odio": e.as_list(label=2),
                           "pesos_predita": e.as_list(label=int(r.pred_v2))})
    df = pd.DataFrame(linhas)
    df.to_csv(cfg.out_dir / "lime_exemplos.csv", index=False)

    def top(nome, k=12):
        acc = defaultdict(list)
        for pesos in df[df.grupo == nome]["pesos_odio"]:
            for w, v in pesos:
                acc[w].append(v)
        s = sorted(((w, np.mean(v), len(v)) for w, v in acc.items() if len(v) >= 2),
                   key=lambda t: -t[1])
        return s[:k]
    esc = lambda w: w.replace("\\", "").replace("&", "\\&").replace("%", "\\%") \
        .replace("_", "\\_").replace("#", "\\#").replace("$", "\\$")
    a, b = top("falso_odio"), top("odio_correto")
    L = ["\\begin{tabular}{lrrlrr}", "\\toprule",
         "\\multicolumn{3}{c}{Falsos positivos de ódio} & \\multicolumn{3}{c}{Ódio detectado corretamente} \\\\",
         "\\cmidrule(lr){1-3}\\cmidrule(lr){4-6}",
         "Termo & Peso & $n$ & Termo & Peso & $n$ \\\\", "\\midrule"]
    for i in range(max(len(a), len(b))):
        c1 = f"{esc(a[i][0])} & {a[i][1]:.3f} & {a[i][2]}".replace(".", ",") if i < len(a) else " & & "
        c2 = f"{esc(b[i][0])} & {b[i][1]:.3f} & {b[i][2]}".replace(".", ",") if i < len(b) else " & & "
        L.append(f"{c1} & {c2} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (cfg.out_dir / "tab_lime.tex").write_text("\n".join(L), encoding="utf-8")
    print(df.groupby("grupo").size())
    return df
