"""Orquestra o experimento completo. Cada etapa é retomável."""
import pandas as pd

from avaliacao import avaliar_tudo
from baseline_svm import rodar_baseline
from config import Config
from treino_xlmr import treinar_fold
from unificacao import carregar_folds, criar_folds, unificar


def preparar_dados(cfg: Config, refazer: bool = False):
    cfg.criar_pastas()
    arq = cfg.data_dir / "base_unificada.parquet"
    if arq.exists() and (cfg.data_dir / "folds.npz").exists() and not refazer:
        return pd.read_parquet(arq), carregar_folds(cfg)
    df = unificar(cfg)
    return df, criar_folds(cfg, df)


def treinar_tudo(cfg: Config, df, folds, versoes=("v1", "v2"), **kw):
    for k in range(cfg.n_folds):
        for v in versoes:
            treinar_fold(cfg, df, folds, k, v, **kw)


def rodar_tudo(cfg: Config, **kw):
    df, folds = preparar_dados(cfg)
    rodar_baseline(cfg, df, folds)
    treinar_tudo(cfg, df, folds, **kw)
    return avaliar_tudo(cfg, df, folds)
