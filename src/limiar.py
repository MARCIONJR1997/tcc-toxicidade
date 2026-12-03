"""
V3: ajuste do limiar de decisão por classe.

Regra de decisão hierárquica, na ordem de gravidade:
    ódio      se p(ódio) >= t_odio
    ofensivo  senão, se p(ofensivo) >= t_ofen
    neutro    caso contrário

Os dois limiares são escolhidos numa grade (0,05 a 0,95, passo 0,05) com o
procedimento GHOST (Esposito et al., 2021): sorteiam-se N subconjuntos
estratificados de 20% do conjunto de ajuste, calcula-se a métrica de cada par
de limiares em cada subconjunto, toma-se a mediana e escolhe-se o par de
maior mediana. A métrica otimizada é o F1 macro (critério central do
trabalho), em linha com Lipton, Elkan e Naryanaswamy (2014).

O argmax (decisão da V2) também concorre como candidato; assim a V3 só
difere da V2 quando o ajuste de limiar melhora a validação.

Diferença em relação ao GHOST original: lá os subconjuntos saem do próprio
conjunto de treino. Um Transformer ajustado quase memoriza o treino (as
probabilidades ficam perto de 0 ou 1), o que tornaria o ajuste inútil; por
isso os subconjuntos são sorteados da validação interna de cada fold, que o
modelo não viu durante a atualização dos pesos. O teste nunca é usado.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def decidir(probs: np.ndarray, t_odio: float, t_ofen: float) -> np.ndarray:
    """t_odio/t_ofen = NaN significa "sem ajuste": usa o argmax (regra da V2)."""
    if t_odio is None or np.isnan(t_odio):
        return probs.argmax(1)
    return np.where(probs[:, 2] >= t_odio, 2, np.where(probs[:, 1] >= t_ofen, 1, 0))


def _macro_f1_lote(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """F1 macro de várias predições de uma vez. P: (n_combinacoes, n)."""
    C = P.shape[0]
    codigos = y[None, :] * 3 + P + (np.arange(C) * 9)[:, None]
    cm = np.bincount(codigos.ravel(), minlength=C * 9).reshape(C, 3, 3)  # [real, pred]
    tp = np.diagonal(cm, axis1=1, axis2=2).astype(float)
    fp = cm.sum(axis=1) - tp
    fn = cm.sum(axis=2) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return f1.mean(axis=1)


def ghost_limiares(y: np.ndarray, probs: np.ndarray, grade, n_sub=100, frac=0.2, seed=42):
    pares = list(itertools.product(grade, grade))           # (t_odio, t_ofen)
    pares.sort(key=lambda p: abs(p[0] - 0.5) + abs(p[1] - 0.5))
    # candidato 0 = argmax (decisão da V2). Como np.argmax devolve o primeiro
    # máximo, em caso de empate a V3 fica idêntica à V2: o limiar só muda a
    # decisão se melhorar a mediana do F1 macro nos subconjuntos.
    pares = [(float("nan"), float("nan"))] + pares
    P = np.stack([decidir(probs, a, b) for a, b in pares])
    sss = StratifiedShuffleSplit(n_splits=n_sub, train_size=frac, random_state=seed)
    notas = np.stack([_macro_f1_lote(y[idx], P[:, idx])
                      for idx, _ in sss.split(np.zeros(len(y)), y)])   # (n_sub, C)
    mediana = np.median(notas, axis=0)
    melhor = int(np.argmax(mediana))
    return {"t_odio": pares[melhor][0], "t_ofen": pares[melhor][1],
            "f1_mediana_val": float(mediana[melhor]),
            "grade": pares, "mediana": mediana}
