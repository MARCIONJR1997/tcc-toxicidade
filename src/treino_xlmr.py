"""
Fine-tuning do XLM-RoBERTa (V1 = texto bruto; V2 = texto pré-processado).

Para cada fold k:
  * treina em treino_k (+ ToxiGen, se habilitado), com focal loss
    e pesos de classe calculados no próprio treino_k;
  * usa val_k para early stopping (paciência 2, métrica F1 macro);
  * salva as probabilidades de val_k e teste_k em predicoes/<versao>_fold<k>.npz.

Se o arquivo do fold já existir, o fold é pulado: dá para retomar o
experimento depois de uma queda do Colab sem perder o que já rodou.
"""
from __future__ import annotations

import inspect
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)

from config import Config, NOMES_CLASSES
from fontes import carregar_toxigen
from preprocessamento import normalizar, texto_bruto


class _DS(torch.utils.data.Dataset):
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


def focal_loss(logits, labels, alpha=None, gamma=2.0):
    """Focal loss multiclasse: FL = -alpha_y * (1 - p_y)^gamma * log(p_y).
    Com gamma = 0 reduz-se à entropia cruzada ponderada por alpha."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    logp_y = logp.gather(1, labels.unsqueeze(1)).squeeze(1)
    p_y = logp_y.exp()
    perda = -((1 - p_y) ** gamma) * logp_y
    if alpha is not None:
        perda = alpha.to(perda.device, dtype=perda.dtype)[labels] * perda
        return perda.sum() / alpha.to(perda.device, dtype=perda.dtype)[labels].sum()
    return perda.mean()


class TrainerPonderado(Trainer):
    """Trainer com perda sensível ao desbalanceamento:
    focal loss com pesos de classe (padrão) ou entropia cruzada ponderada."""

    def __init__(self, *a, pesos=None, perda="focal", gamma=2.0, **kw):
        super().__init__(*a, **kw)
        self.pesos, self.tipo_perda, self.gamma = pesos, perda, gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        g = self.gamma if self.tipo_perda == "focal" else 0.0
        loss = focal_loss(outputs.logits, labels, self.pesos, g)
        return (loss, outputs) if return_outputs else loss


def _metricas(eval_pred):
    logits, labels = eval_pred
    pred = np.asarray(logits).argmax(-1)
    return {"macro_f1": f1_score(labels, pred, average="macro", labels=[0, 1, 2], zero_division=0)}


def _args(cfg: Config, out: Path, n_train: int) -> TrainingArguments:
    params = inspect.signature(TrainingArguments.__init__).parameters
    chave_eval = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kw = dict(
        output_dir=str(out),
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size * 4,
        num_train_epochs=cfg.max_epocas,
        warmup_ratio=cfg.warmup_ratio,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2, save_only_model=True,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        seed=cfg.seed,
        data_seed=cfg.seed,
        group_by_length=True,
        logging_steps=max(10, n_train // (cfg.batch_size * 20)),
        report_to="none",
        dataloader_num_workers=2,
    )
    kw[chave_eval] = "epoch"
    return TrainingArguments(**{k: v for k, v in kw.items() if k in params})


def _toxigen_para_fold(cfg: Config, n_odio_treino: int, k: int) -> pd.DataFrame:
    if not cfg.usar_toxigen:
        return pd.DataFrame(columns=["text", "label", "source"])
    tg = carregar_toxigen(cfg)
    n = min(len(tg), int(cfg.toxigen_razao_max * n_odio_treino))
    if cfg.smoke_test:
        n = min(n, 20)
    return tg.sample(n=n, random_state=cfg.seed + k)


def treinar_fold(cfg: Config, df: pd.DataFrame, folds: dict, k: int, versao: str,
                 dir_tmp: Path = Path("/content/ckpt_tmp")) -> Path:
    assert versao in ("v1", "v2")
    destino = cfg.preds_dir / f"{versao}_fold{k}.npz"
    if destino.exists():
        print(f"[{versao} fold {k}] já existe, pulando.")
        return destino
    set_seed(cfg.seed)
    coluna = "text_v1" if versao == "v1" else "text_v2"
    fn_txt = texto_bruto if versao == "v1" else normalizar

    tr, va, te = folds[f"treino_{k}"], folds[f"val_{k}"], folds[f"teste_{k}"]
    x_tr = df[coluna].values[tr].tolist()
    y_tr = df["label"].values[tr]
    tg = _toxigen_para_fold(cfg, int((y_tr == 2).sum()), k)
    if len(tg):
        x_tr += [fn_txt(t) for t in tg["text"]]
        y_tr = np.concatenate([y_tr, tg["label"].values])

    # Classes ausentes do treino (ex.: base só com ofensa e ódio) recebem peso 0.
    presentes = np.unique(y_tr)
    pesos = np.zeros(3)
    pesos[presentes] = compute_class_weight("balanced", classes=presentes, y=y_tr)
    print(f"[{versao} fold {k}] treino={len(y_tr)} (ToxiGen={len(tg)}) "
          f"val={len(va)} teste={len(te)} pesos={np.round(pesos, 3)}")

    tok = AutoTokenizer.from_pretrained(cfg.modelo)
    enc = lambda xs: tok(xs, truncation=True, max_length=cfg.max_len)
    ds_tr = _DS(enc(x_tr), y_tr)
    ds_va = _DS(enc(df[coluna].values[va].tolist()), df["label"].values[va])
    ds_te = _DS(enc(df[coluna].values[te].tolist()))

    modelo = AutoModelForSequenceClassification.from_pretrained(
        cfg.modelo, num_labels=3,
        id2label={i: n for i, n in enumerate(NOMES_CLASSES)},
        label2id={n: i for i, n in enumerate(NOMES_CLASSES)})

    out = dir_tmp / f"{versao}_fold{k}"
    kw_tok = ("processing_class" if "processing_class" in
              inspect.signature(Trainer.__init__).parameters else "tokenizer")
    trainer = TrainerPonderado(
        model=modelo, args=_args(cfg, out, len(y_tr)),
        train_dataset=ds_tr, eval_dataset=ds_va,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=_metricas,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.paciencia_early_stopping)],
        pesos=torch.tensor(pesos, dtype=torch.float),
        perda=cfg.perda, gamma=cfg.gamma_focal,
        **{kw_tok: tok})

    t0 = time.time()
    trainer.train()
    t_treino = time.time() - t0

    soft = lambda ds: torch.softmax(torch.tensor(trainer.predict(ds).predictions), -1).numpy()
    t0 = time.time()
    p_te = soft(ds_te)
    t_inf = (time.time() - t0) / max(1, len(te))
    p_va = soft(ds_va)

    hist = [h for h in trainer.state.log_history if "eval_macro_f1" in h]
    melhor = max(hist, key=lambda h: h["eval_macro_f1"]) if hist else {}
    np.savez(destino, val_idx=va, val_probs=p_va, test_idx=te, test_probs=p_te,
             pesos=pesos, n_treino=len(y_tr), n_toxigen=len(tg),
             tempo_treino_s=t_treino, tempo_inferencia_s_msg=t_inf,
             melhor_epoca=melhor.get("epoch", np.nan),
             epocas_rodadas=hist[-1]["epoch"] if hist else np.nan,
             historico=json.dumps(hist))

    if k == 0 and versao == "v2" and cfg.salvar_modelo_fold0:
        destino_modelo = cfg.base_dir / "modelo_v2_fold0"
        trainer.save_model(str(destino_modelo))
        tok.save_pretrained(str(destino_modelo))
    shutil.rmtree(out, ignore_errors=True)
    del trainer, modelo
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{versao} fold {k}] ok em {t_treino/60:.1f} min -> {destino}")
    return destino
