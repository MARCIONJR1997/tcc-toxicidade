"""Conta, por idioma e classe, em quantas mensagens cada termo aparece.
Gera freq_termos_por_classe.csv, usado por nuvens_palavras.py."""
import collections
import re

import pandas as pd


def contar_termos(cfg, n_termos=500):
    df = pd.read_parquet(cfg.data_dir / "base_unificada.parquet")
    linhas = []
    for (lang, y), g in df.groupby(["lang", "label"]):
        c = collections.Counter()
        for t in g["text"].astype(str):
            c.update(set(re.findall(r"[a-záàâãéêíóôõúüç]{3,}", t.lower())))
        for w, n in c.most_common(n_termos):
            linhas.append((lang, int(y), w, n, len(g)))
    out = pd.DataFrame(linhas, columns=["lang", "classe", "termo", "n_docs", "n_classe"])
    out.to_csv(cfg.out_dir / "freq_termos_por_classe.csv", index=False)
    return out
