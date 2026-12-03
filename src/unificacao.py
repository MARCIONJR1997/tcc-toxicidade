"""
Unificação das sete bases, deduplicação, limitação opcional de neutros
(desativada no experimento) e criação das partições da validação cruzada estratificada (5 folds).

Saídas em cfg.data_dir:
  base_unificada.parquet   uma linha por mensagem (texto bruto + texto V2)
  folds.npz                índices de treino / validação interna / teste por fold
  estatisticas_bases.csv   quanto cada etapa removeu, por base
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import Config, NOMES_CLASSES
from fontes import LOADERS, COLS, carregar_base_propria
from preprocessamento import normalizar, texto_bruto


def _limitar_neutros(df: pd.DataFrame, cap, rng) -> pd.DataFrame:
    if cap is None:
        return df
    partes = []
    for fonte, g in df.groupby("source", sort=False):
        neutros = g[g.label == 0]
        if len(neutros) <= cap:
            partes.append(g)
            continue
        if g["conv_id"].notna().all():
            # base conversacional: sorteia conversas inteiras
            convs = g["conv_id"].unique()
            rng.shuffle(convs)
            n_neutro_conv = g[g.label == 0].groupby("conv_id").size()
            acumulado, escolhidas = 0, []
            for c in convs:
                escolhidas.append(c)
                acumulado += int(n_neutro_conv.get(c, 0))
                if acumulado >= cap:
                    break
            partes.append(g[g.conv_id.isin(escolhidas)])
        else:
            manter = neutros.sample(n=cap, random_state=int(rng.integers(1e9)))
            partes.append(pd.concat([g[g.label != 0], manter]))
    return pd.concat(partes).sort_index()


def unificar(cfg: Config) -> pd.DataFrame:
    cfg.criar_pastas()
    rng = np.random.default_rng(cfg.seed)
    stats, partes = [], []
    for nome in list(cfg.usar_bases) + list(cfg.bases_proprias):
        print(f"-> {nome}")
        df = LOADERS[nome](cfg) if nome in LOADERS else carregar_base_propria(cfg, nome)
        if cfg.smoke_test:
            df = df.groupby("label").head(60).reset_index(drop=True)
        df["text_v1"] = df["text"].map(texto_bruto)
        df["text_v2"] = df["text"].map(normalizar)
        n0 = len(df)
        df = df[df["text_v2"].str.len() > 0]
        stats.append({"base": df["source"].iat[0] if len(df) else nome,
                      "apos_mapeamento": n0, "vazios": n0 - len(df)})
        partes.append(df)

    todos = pd.concat(partes, ignore_index=True)

    # deduplicação (chave = texto normalizado da V2)
    # Mensagens conversacionais (CONDA) não são deduplicadas: "gg" ou "lol"
    # repetem-se legitimamente em partidas distintas e removê-las quebraria o
    # histórico usado pela V4.
    conv = todos["conv_id"].notna()
    nc = todos[~conv].copy()
    # Para cada texto repetido conta-se quantas vezes aparece com cada rótulo.
    # Se um rótulo é estritamente majoritário, mantém-se uma única ocorrência
    # com esse rótulo (voto da maioria); em caso de empate, todas as ocorrências
    # são descartadas, pois não há critério objetivo para escolher.
    cont = nc.groupby(["text_v2", "label"]).size().unstack(fill_value=0)
    ordenado = np.sort(cont.values, axis=1)
    empate = ordenado[:, -1] == ordenado[:, -2] if cont.shape[1] > 1 else np.zeros(len(cont), bool)
    multi = (cont > 0).sum(axis=1) > 1
    rotulo_maioria = cont.idxmax(axis=1)
    textos_empate = set(cont.index[empate & multi.values])
    textos_resolvidos = set(cont.index[~empate & multi.values])
    m_empate = nc["text_v2"].isin(textos_empate)
    # nos textos resolvidos, fica a primeira ocorrência que tem o rótulo majoritário
    maioria_da_linha = nc["text_v2"].map(rotulo_maioria)
    m_minoria = nc["text_v2"].isin(textos_resolvidos) & (nc["label"] != maioria_da_linha)
    restantes = ~m_empate & ~m_minoria
    dup_entre_restantes = nc.loc[restantes, "text_v2"].duplicated(keep="first")
    m_dup = pd.Series(False, index=nc.index)
    m_dup.loc[dup_entre_restantes.index] = dup_entre_restantes.values
    for s in stats:
        f = nc["source"] == s["base"]
        s["conflitos_removidos"] = int((m_empate & f).sum())
        s["conflitos_por_maioria"] = int((m_minoria & f).sum())
        s["duplicatas_removidas"] = int((m_dup & f).sum())
    nc = nc[restantes & ~m_dup]
    todos = pd.concat([nc, todos[conv]], ignore_index=False).sort_index()

    # limitação de neutros por base
    antes = todos.groupby("source").size()
    todos = _limitar_neutros(todos, cfg.max_neutros_por_base, rng)
    depois = todos.groupby("source").size()
    for s in stats:
        s["neutros_amostrados_fora"] = int(antes.get(s["base"], 0) - depois.get(s["base"], 0))
        g = todos[todos.source == s["base"]]
        for k, nome in enumerate(NOMES_CLASSES):
            s[f"final_{nome}"] = int((g.label == k).sum())
        s["final_total"] = int(len(g))

    todos = todos.reset_index(drop=True)
    todos["uid"] = np.arange(len(todos))
    todos["grupo_cv"] = todos["conv_id"].fillna("m" + todos["uid"].astype(str))

    todos.to_parquet(cfg.data_dir / "base_unificada.parquet", index=False)
    pd.DataFrame(stats).to_csv(cfg.data_dir / "estatisticas_bases.csv", index=False)
    print(pd.DataFrame(stats).to_string(index=False))
    print("\nDistribuição final:\n", todos.label.value_counts().sort_index())
    return todos


def criar_folds(cfg: Config, df: pd.DataFrame) -> dict:
    """StratifiedGroupKFold estratificado por (base, classe) e agrupado por
    conversa, de modo que mensagens de uma mesma partida do CONDA nunca fiquem
    divididas entre treino e teste. De cada treino separa-se ~10% (também
    estratificado e agrupado) como validação interna."""
    codigos = {s: i for i, s in enumerate(sorted(df.source.unique()))}
    y_estrato = df["label"].values * 100 + df["source"].map(codigos).values
    grupos = df["grupo_cv"].values
    externo = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    folds = {}
    n_int = max(2, int(round(1 / cfg.frac_validacao_interna)))
    for k, (tr, te) in enumerate(externo.split(np.zeros(len(df)), y_estrato, grupos)):
        interno = StratifiedGroupKFold(n_splits=n_int, shuffle=True, random_state=cfg.seed + k)
        tr_rel, va_rel = next(interno.split(np.zeros(len(tr)), y_estrato[tr], grupos[tr]))
        folds[f"treino_{k}"] = tr[tr_rel]
        folds[f"val_{k}"] = tr[va_rel]
        folds[f"teste_{k}"] = te
        assert not set(grupos[te]) & set(grupos[tr]), "vazamento de conversa entre folds"
    np.savez(cfg.data_dir / "folds.npz", **folds)
    resumo = {k: int(len(v)) for k, v in folds.items()}
    (cfg.data_dir / "folds_resumo.json").write_text(json.dumps(resumo, indent=2))
    print(resumo)
    return folds


def carregar_folds(cfg: Config) -> dict:
    z = np.load(cfg.data_dir / "folds.npz")
    return {k: z[k] for k in z.files}
