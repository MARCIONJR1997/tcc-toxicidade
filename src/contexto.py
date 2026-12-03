"""
V4: pós-processamento contextual sobre a saída da V3.

R1 - alvo coletivo. Se a mensagem não menciona nenhum termo de grupo
     protegido (léxico em lexicos/grupos_protegidos.txt), uma fração (1-alpha)
     da probabilidade de ódio é transferida para "ofensivo": sem alvo coletivo
     explícito, a agressão é tratada como ofensa, não como ódio. alpha = 1
     desliga a regra.

R2 - histórico da conversa. Vale só para mensagens com histórico (CONDA, após
     a unificação). Se a V3 marcou a mensagem como neutra, mas sua
     probabilidade tóxica (p_ofen + p_odio) é limítrofe (>= beta) e alguma das
     `janela` mensagens anteriores da mesma conversa tem probabilidade tóxica
     >= gamma, a mensagem passa a "ofensivo" (escalada; WELD et al., 2021).
     beta > 1 desliga a regra.

alpha, beta e gamma são escolhidos na validação interna de cada fold. Em caso
de empate, vence a configuração que desliga as regras: uma regra só é ativada
se melhorar a validação.
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from limiar import decidir

LEXICO_PADRAO = Path(__file__).resolve().parent.parent / "lexicos" / "grupos_protegidos.txt"


def carregar_lexico(caminho: Path = LEXICO_PADRAO) -> re.Pattern:
    termos = []
    for linha in Path(caminho).read_text(encoding="utf-8").splitlines():
        linha = linha.split("#", 1)[0].strip()
        if linha:
            termos.append(linha)
    return re.compile(r"(?<!\w)(?:" + "|".join(termos) + r")(?!\w)", re.IGNORECASE)


def menciona_grupo(textos, rx: re.Pattern) -> np.ndarray:
    return np.array([bool(rx.search(t or "")) for t in textos])


def _toxicidade_contexto(sub: pd.DataFrame, p_tox: np.ndarray, janela: int) -> np.ndarray:
    """Para cada linha, máximo de p_tox nas `janela` mensagens anteriores da
    mesma conversa (NaN se não houver histórico)."""
    ctx = np.full(len(sub), np.nan)
    tem = sub["conv_id"].notna().values
    if not tem.any():
        return ctx
    aux = pd.DataFrame({"pos": np.arange(len(sub))[tem],
                        "conv": sub["conv_id"].values[tem],
                        "turno": sub["turn_idx"].values[tem],
                        "p": p_tox[tem]}).sort_values(["conv", "turno"])
    anterior = (aux.groupby("conv")["p"]
                .transform(lambda s: s.shift(1).rolling(janela, min_periods=1).max()))
    ctx[aux["pos"].values] = anterior.values
    return ctx


def aplicar_regras(sub: pd.DataFrame, probs: np.ndarray, t_odio: float, t_ofen: float,
                   alpha: float, beta: float, gamma: float, janela: int,
                   grupo: np.ndarray):
    p = probs.copy()
    # R1
    sem_grupo = ~grupo
    transf = (1 - alpha) * p[sem_grupo, 2]
    p[sem_grupo, 2] -= transf
    p[sem_grupo, 1] += transf
    pred = decidir(p, t_odio, t_ofen)
    # R2
    p_tox = p[:, 1] + p[:, 2]
    ctx = _toxicidade_contexto(sub, p_tox, janela)
    sobe = (pred == 0) & (p_tox >= beta) & (np.nan_to_num(ctx, nan=-1) >= gamma)
    pred = pred.copy()
    pred[sobe] = 1
    return pred, p, {"r2_elevadas": int(sobe.sum())}


def ajustar_regras(sub_val: pd.DataFrame, y_val, probs_val, t_odio, t_ofen, cfg, grupo_val):
    combos = list(itertools.product(cfg.grade_alpha, cfg.grade_beta, cfg.grade_gamma))
    # configurações "desligadas" primeiro (alpha=1, beta>1): vencem empates
    combos.sort(key=lambda c: (-(c[0] >= 1.0) - (c[1] > 1.0), c))
    melhor, melhor_f1 = None, -1.0
    for a, b, g in combos:
        pred, _, _ = aplicar_regras(sub_val, probs_val, t_odio, t_ofen, a, b, g,
                                    cfg.janela_contexto, grupo_val)
        f1 = f1_score(y_val, pred, average="macro", labels=[0, 1, 2], zero_division=0)
        if f1 > melhor_f1 + 1e-12:
            melhor, melhor_f1 = (a, b, g), f1
    return {"alpha": melhor[0], "beta": melhor[1], "gamma": melhor[2], "f1_val": melhor_f1}
