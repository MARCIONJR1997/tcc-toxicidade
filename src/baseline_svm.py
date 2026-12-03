"""
Baseline clássico: TF-IDF (palavras 1-2 + caracteres 2-5) +
SVM linear com pesos de classe balanceados, nos mesmos folds do XLM-RoBERTa.
Usa o texto pré-processado (mesma entrada da V2). Serve como piso.
"""
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from config import Config


def rodar_baseline(cfg: Config, df: pd.DataFrame, folds: dict):
    for k in range(cfg.n_folds):
        destino = cfg.preds_dir / f"svm_fold{k}.npz"
        if destino.exists():
            print(f"[svm fold {k}] já existe, pulando.")
            continue
        tr, te = folds[f"treino_{k}"], folds[f"teste_{k}"]
        x = df["text_v2"].values
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                             sublinear_tf=True, max_features=300_000)
        t0 = time.time()
        Xtr = hstack([vw.fit_transform(x[tr]), vc.fit_transform(x[tr])]).tocsr()
        Xte = hstack([vw.transform(x[te]), vc.transform(x[te])]).tocsr()
        svm = LinearSVC(C=1.0, class_weight="balanced", random_state=cfg.seed, max_iter=5000)
        svm.fit(Xtr, df["label"].values[tr])
        bruto = svm.decision_function(Xte)
        if bruto.ndim == 1:                  # só duas classes no treino
            bruto = np.stack([-bruto, bruto], axis=1)
        # matriz (n, 3); classes ausentes do treino ficam com escore mínimo
        scores = np.full((len(te), 3), -1e9)
        scores[:, svm.classes_] = bruto
        np.savez(destino, test_idx=te, test_scores=scores, tempo_treino_s=time.time() - t0)
        print(f"[svm fold {k}] ok")
