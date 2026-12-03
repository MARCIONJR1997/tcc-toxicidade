"""
Monta as predições out-of-fold das cinco configurações (SVM, V1, V2, V3, V4),
calcula as métricas e os testes estatísticos e gera as tabelas .tex, as
figuras .pdf, o arquivo resultados_macros.tex e as planilhas de erros.
"""
from __future__ import annotations

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from config import Config, NOMES_CLASSES
from contexto import ajustar_regras, aplicar_regras, carregar_lexico, menciona_grupo
from limiar import _macro_f1_lote, decidir, ghost_limiares

VERSOES = ["svm", "v1", "v2", "v3", "v4"]
ROTULO = {"svm": "SVM + TF-IDF", "v1": "V1", "v2": "V2", "v3": "V3", "v4": "V4"}
CHAVE_CLASSE = ["neutro", "ofensivo", "odio"]
COMPARACOES = [("svm", "v1"), ("v1", "v2"), ("v2", "v3"), ("v3", "v4"), ("v1", "v4")]


# montagem OOF
def montar_oof(cfg: Config, df: pd.DataFrame, folds: dict):
    rx = carregar_lexico()
    grupo_todos = menciona_grupo(df["text_v2"].values, rx)
    linhas, params = [], []
    for k in range(cfg.n_folds):
        z1 = np.load(cfg.preds_dir / f"v1_fold{k}.npz")
        z2 = np.load(cfg.preds_dir / f"v2_fold{k}.npz")
        zs = np.load(cfg.preds_dir / f"svm_fold{k}.npz")
        te, va = z2["test_idx"], z2["val_idx"]
        assert np.array_equal(te, z1["test_idx"]) and np.array_equal(te, zs["test_idx"])
        y_va = df["label"].values[va]

        # V3: limiares na validação interna (GHOST)
        g = ghost_limiares(y_va, z2["val_probs"], cfg.grade_limiares,
                           cfg.ghost_n_subconjuntos, cfg.ghost_frac_subconjunto, cfg.seed + k)
        pred_v3 = decidir(z2["test_probs"], g["t_odio"], g["t_ofen"])

        # V4: regras ajustadas na mesma validação interna
        sub_va, sub_te = df.iloc[va], df.iloc[te]
        r = ajustar_regras(sub_va, y_va, z2["val_probs"], g["t_odio"], g["t_ofen"],
                           cfg, grupo_todos[va])
        pred_v4, p_v4, info = aplicar_regras(sub_te, z2["test_probs"], g["t_odio"], g["t_ofen"],
                                             r["alpha"], r["beta"], r["gamma"],
                                             cfg.janela_contexto, grupo_todos[te])
        params.append({
            "fold": k, "t_odio": g["t_odio"], "t_ofen": g["t_ofen"],
            "f1_val_v3": g["f1_mediana_val"], "alpha": r["alpha"], "beta": r["beta"],
            "gamma": r["gamma"], "f1_val_v4": r["f1_val"], "r2_elevadas_teste": info["r2_elevadas"],
            "v1_melhor_epoca": float(z1["melhor_epoca"]), "v2_melhor_epoca": float(z2["melhor_epoca"]),
            "v1_tempo_min": float(z1["tempo_treino_s"]) / 60, "v2_tempo_min": float(z2["tempo_treino_s"]) / 60,
            "v2_inferencia_ms": float(z2["tempo_inferencia_s_msg"]) * 1000,
            "n_treino": int(z2["n_treino"]), "n_toxigen": int(z2["n_toxigen"]),
            "pesos": [float(x) for x in z2["pesos"]],
        })
        bloco = pd.DataFrame({
            "uid": df["uid"].values[te], "fold": k, "y": df["label"].values[te],
            "source": df["source"].values[te], "lang": df["lang"].values[te],
            "text": df["text_v1"].values[te], "grupo": grupo_todos[te],
            "pred_svm": zs["test_scores"].argmax(1),
            "pred_v1": z1["test_probs"].argmax(1), "pred_v2": z2["test_probs"].argmax(1),
            "pred_v3": pred_v3, "pred_v4": pred_v4,
        })
        for c in range(3):
            bloco[f"s_svm_{c}"] = zs["test_scores"][:, c]
            bloco[f"s_v1_{c}"] = z1["test_probs"][:, c]
            bloco[f"s_v2_{c}"] = z2["test_probs"][:, c]
            bloco[f"s_v3_{c}"] = z2["test_probs"][:, c]      # limiar não muda o escore
            bloco[f"s_v4_{c}"] = p_v4[:, c]
        linhas.append(bloco)
    oof = pd.concat(linhas, ignore_index=True)
    params = pd.DataFrame(params)
    oof.to_parquet(cfg.out_dir / "predicoes_oof.parquet", index=False)
    params.to_csv(cfg.out_dir / "parametros_por_fold.csv", index=False)
    return oof, params


# métricas
def _auc_ovr(y, S):
    vals = [roc_auc_score(y == c, S[:, c]) for c in range(3) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(vals)) if vals else float("nan")


def metricas(y, pred, S=None) -> dict:
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    nao_odio = y != 2
    # F1 macro sobre as classes presentes nos rótulos (bases sem alguma das três
    # classes não são penalizadas pela classe ausente).
    presentes = sorted(set(np.asarray(y).tolist()))
    m = {"f1_macro": f1_score(y, pred, average="macro", labels=presentes, zero_division=0),
         "acuracia": accuracy_score(y, pred),
         "fp_odio": int(((pred == 2) & nao_odio).sum()),
         "fp_odio_de_ofensivo": int(((pred == 2) & (y == 1)).sum()),
         "fp_odio_de_neutro": int(((pred == 2) & (y == 0)).sum()),
         "fpr_odio": float(((pred == 2) & nao_odio).sum() / max(1, nao_odio.sum())),
         "fn_odio": int(((pred != 2) & (y == 2)).sum())}
    for i, c in enumerate(CHAVE_CLASSE):
        m[f"prec_{c}"], m[f"rec_{c}"], m[f"f1_{c}"], m[f"sup_{c}"] = p[i], r[i], f[i], int(sup[i])
    if S is not None:
        m["auc"] = _auc_ovr(y, S)
    return m


def tabela_por_fold(oof):
    reg = []
    for k, g in oof.groupby("fold"):
        for v in VERSOES:
            S = g[[f"s_{v}_{c}" for c in range(3)]].values
            reg.append({"fold": k, "versao": v, **metricas(g.y.values, g[f"pred_{v}"].values, S)})
    return pd.DataFrame(reg)


def _f1_bootstrap(y, pa, pb, n, seed):
    rng = np.random.default_rng(seed)
    N = len(y)
    deltas = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        fa, fb = _macro_f1_lote(y[idx], np.stack([pa[idx], pb[idx]]))
        deltas[i] = fb - fa
    return np.percentile(deltas, [2.5, 97.5])


def _mcnemar(y, pa, pb):
    ca, cb = pa == y, pb == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    if b + c == 0:
        return b, c, 1.0
    if b + c < 25:
        return b, c, float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(stats.chi2.sf(chi2, 1))


def comparacoes(cfg, oof, por_fold):
    reg = []
    y = oof.y.values
    for a, b in COMPARACOES:
        fa = por_fold[por_fold.versao == a].sort_values("fold").f1_macro.values
        fb = por_fold[por_fold.versao == b].sort_values("fold").f1_macro.values
        t = stats.ttest_rel(fb, fa) if len(fa) > 1 else None
        pa, pb = oof[f"pred_{a}"].values, oof[f"pred_{b}"].values
        ic = _f1_bootstrap(y, pa, pb, cfg.n_bootstrap if not cfg.smoke_test else 50, cfg.seed)
        nb, nc, p_mc = _mcnemar(y, pa, pb)
        reg.append({"a": a, "b": b, "delta_media_folds": float(np.mean(fb - fa)),
                    "delta_oof": float(f1_score(y, pb, average="macro") - f1_score(y, pa, average="macro")),
                    "ic_inf": float(ic[0]), "ic_sup": float(ic[1]),
                    "p_ttest": float(t.pvalue) if t is not None and not math.isnan(t.pvalue) else float("nan"),
                    "mcnemar_so_a_acerta": nb, "mcnemar_so_b_acerta": nc, "p_mcnemar": p_mc})
    return pd.DataFrame(reg)


def por_fonte(oof):
    reg = []
    for s, g in oof.groupby("source"):
        presentes = sorted(set(g.y.unique()))
        for v in VERSOES:
            reg.append({"fonte": s, "versao": v, "n": len(g),
                        "f1_macro": f1_score(g.y, g[f"pred_{v}"], average="macro",
                                             labels=presentes, zero_division=0),
                        "fp_odio": int(((g[f"pred_{v}"] == 2) & (g.y != 2)).sum())})
    return pd.DataFrame(reg)


# saída LaTeX
def _n(x, casas=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{casas}f}".replace(".", ",")


def _p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "$<$0,001" if p < 0.001 else _n(p, 3)


def _pct(x, casas=1):
    return _n(100 * x, casas) + "\\%"


def _int(x):
    return f"{int(x):,}".replace(",", ".")


def escrever_macros(cfg, df_stats, oof, por_fold, comp, params, fonte_df):
    M = {}
    for _, r in df_stats.iterrows():
        s = r["base"].lower().replace("-", "")
        for c, cc in zip(NOMES_CLASSES, CHAVE_CLASSE):
            M[f"base_{s}_{cc}"] = _int(r[f"final_{c}"])
        M[f"base_{s}_total"] = _int(r["final_total"])
        M[f"base_{s}_dup"] = _int(r.get("duplicatas_removidas", 0))
        M[f"base_{s}_conf"] = _int(r.get("conflitos_removidos", 0))
    for c, cc in zip(NOMES_CLASSES, CHAVE_CLASSE):
        M[f"base_total_{cc}"] = _int(df_stats[f"final_{c}"].sum())
        M[f"base_pct_{cc}"] = _pct(df_stats[f"final_{c}"].sum() / df_stats["final_total"].sum())
    M["base_total"] = _int(df_stats["final_total"].sum())
    M["base_dup_total"] = _int(df_stats["duplicatas_removidas"].sum())
    M["base_conf_total"] = _int(df_stats["conflitos_removidos"].sum())
    M["base_maioria_total"] = _int(df_stats.get("conflitos_por_maioria", pd.Series([0])).sum())
    M["base_neutros_fora_total"] = _int(df_stats["neutros_amostrados_fora"].sum())

    y = oof.y.values
    for v in VERSOES:
        S = oof[[f"s_{v}_{c}" for c in range(3)]].values
        m = metricas(y, oof[f"pred_{v}"].values, S)
        f = por_fold[por_fold.versao == v]
        M[f"{v}_f1macro"] = _n(f.f1_macro.mean())
        M[f"{v}_f1macro_dp"] = _n(f.f1_macro.std(ddof=1))
        M[f"{v}_f1macro_oof"] = _n(m["f1_macro"])
        M[f"{v}_acc"] = _n(m["acuracia"])
        M[f"{v}_auc"] = _n(m["auc"])
        for c in CHAVE_CLASSE:
            M[f"{v}_f1_{c}"] = _n(m[f"f1_{c}"])
            M[f"{v}_prec_{c}"] = _n(m[f"prec_{c}"])
            M[f"{v}_rec_{c}"] = _n(m[f"rec_{c}"])
        M[f"{v}_fp_odio"] = _int(m["fp_odio"])
        M[f"{v}_fp_odio_ofensivo"] = _int(m["fp_odio_de_ofensivo"])
        M[f"{v}_fp_odio_neutro"] = _int(m["fp_odio_de_neutro"])
        M[f"{v}_fn_odio"] = _int(m["fn_odio"])
        M[f"{v}_fpr_odio"] = _pct(m["fpr_odio"], 2)
    for _, r in comp.iterrows():
        k = f"comp_{r.a}_{r.b}"
        M[f"{k}_delta"] = _n(r.delta_media_folds)
        M[f"{k}_delta_oof"] = _n(r.delta_oof)
        M[f"{k}_ic"] = f"[{_n(r.ic_inf)}; {_n(r.ic_sup)}]"
        M[f"{k}_p_ttest"] = _p(r.p_ttest)
        M[f"{k}_p_mcnemar"] = _p(r.p_mcnemar)
    M["n_teste_total"] = _int(len(oof))
    M["n_folds"] = str(cfg.n_folds)
    M["n_bootstrap"] = _int(cfg.n_bootstrap)
    M["v3_folds_argmax"] = str(int(params.t_odio.isna().sum()))
    M["v3_t_odio_media"] = _n(params.t_odio.mean(), 2)
    M["v3_t_ofen_media"] = _n(params.t_ofen.mean(), 2)
    M["v3_t_odio_faixa"] = f"{_n(params.t_odio.min(), 2)} a {_n(params.t_odio.max(), 2)}"
    M["v3_t_ofen_faixa"] = f"{_n(params.t_ofen.min(), 2)} a {_n(params.t_ofen.max(), 2)}"
    M["v4_folds_r1_ativa"] = str(int((params.alpha < 1).sum()))
    M["v4_folds_r2_ativa"] = str(int((params.beta <= 1).sum()))
    M["v4_r2_elevadas_total"] = _int(params.r2_elevadas_teste.sum())
    M["tempo_treino_v2_min"] = _n(params.v2_tempo_min.mean(), 1)
    M["tempo_treino_v1_min"] = _n(params.v1_tempo_min.mean(), 1)
    M["inferencia_ms"] = _n(params.v2_inferencia_ms.mean(), 2)
    lat = cfg.out_dir / "latencia_cpu_ms.txt"
    M["latencia_cpu_ms"] = _n(float(lat.read_text()), 1) if lat.exists() else "--"
    M["epoca_media_v2"] = _n(params.v2_melhor_epoca.mean(), 1)
    M["n_toxigen_medio"] = _int(params.n_toxigen.mean())
    M["grupo_pct_teste"] = _pct(oof.grupo.mean())
    M["grupo_pct_odio"] = _pct(oof.grupo[oof.y == 2].mean()) if (oof.y == 2).any() else "--"

    linhas = ["% ARQUIVO GERADO AUTOMATICAMENTE por avaliacao.py -- não editar à mão.",
              "\\makeatletter",
              "\\providecommand{\\resdef}[2]{\\expandafter\\def\\csname res@#1\\endcsname{#2}}"]
    linhas += [f"\\resdef{{{k}}}{{{v}}}" for k, v in sorted(M.items())]
    linhas += ["\\makeatother"]
    (cfg.out_dir / "resultados_macros.tex").write_text("\n".join(linhas), encoding="utf-8")
    (cfg.out_dir / "resultados_macros.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    return M


def escrever_tabelas(cfg, df_stats, oof, por_fold, comp, params, fonte_df):
    out = cfg.out_dir
    # Tabela: composição da base unificada
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         "Base & Dup. & Maioria & Empate & Neutro & Ofensivo & Ódio & Total \\\\", "\\midrule"]
    for _, r in df_stats.iterrows():
        L.append(f"{r['base']} & {_int(r['duplicatas_removidas'])} & {_int(r.get('conflitos_por_maioria', 0))} & "
                 f"{_int(r['conflitos_removidos'])} & "
                 f"{_int(r['final_neutro'])} & {_int(r['final_ofensivo'])} & "
                 f"{_int(r['final_ódio'])} & {_int(r['final_total'])} \\\\")
    L += ["\\midrule",
          f"Total & {_int(df_stats.duplicatas_removidas.sum())} & "
          f"{_int(df_stats.get('conflitos_por_maioria', pd.Series([0])).sum())} & "
          f"{_int(df_stats.conflitos_removidos.sum())} & "
          f"{_int(df_stats.final_neutro.sum())} & {_int(df_stats.final_ofensivo.sum())} & "
          f"{_int(df_stats['final_ódio'].sum())} & {_int(df_stats.final_total.sum())} \\\\",
          "\\bottomrule", "\\end{tabular}"]
    (out / "tab_bases.tex").write_text("\n".join(L), encoding="utf-8")

    # Tabela: comparação das versões (média ± dp nos folds)
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         "Versão & F1 macro & F1 neutro & F1 ofensivo & F1 ódio & AUC & FP de ódio \\\\", "\\midrule"]
    y = oof.y.values
    for v in VERSOES:
        f = por_fold[por_fold.versao == v]
        m = metricas(y, oof[f"pred_{v}"].values)
        L.append(f"{ROTULO[v]} & {_n(f.f1_macro.mean())} $\\pm$ {_n(f.f1_macro.std(ddof=1))} & "
                 f"{_n(f.f1_neutro.mean())} & {_n(f.f1_ofensivo.mean())} & {_n(f.f1_odio.mean())} & "
                 f"{_n(f.auc.mean())} & {_int(m['fp_odio'])} \\\\")
        if v == "svm":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_versoes.tex").write_text("\n".join(L), encoding="utf-8")

    # Tabela: precisão e recall por classe (OOF agregado)
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{2}{c}{Neutro} & \\multicolumn{2}{c}{Ofensivo} & \\multicolumn{2}{c}{Ódio} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Versão & P & R & P & R & P & R \\\\", "\\midrule"]
    for v in VERSOES:
        m = metricas(y, oof[f"pred_{v}"].values)
        L.append(f"{ROTULO[v]} & " + " & ".join(
            f"{_n(m[f'prec_{c}'])} & {_n(m[f'rec_{c}'])}" for c in CHAVE_CLASSE) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_prec_rec.tex").write_text("\n".join(L), encoding="utf-8")

    # Tabela: testes estatísticos
    L = ["\\begin{tabular}{lcccc}", "\\toprule",
         "Comparação & $\\Delta$F1 macro & IC 95\\% (bootstrap) & $p$ (t pareado) & $p$ (McNemar) \\\\",
         "\\midrule"]
    for _, r in comp.iterrows():
        L.append(f"{ROTULO[r.a]} $\\rightarrow$ {ROTULO[r.b]} & {_n(r.delta_media_folds)} & "
                 f"[{_n(r.ic_inf)}; {_n(r.ic_sup)}] & {_p(r.p_ttest)} & {_p(r.p_mcnemar)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_estatistica.tex").write_text("\n".join(L), encoding="utf-8")

    # Tabela: parâmetros escolhidos por fold (V3 e V4)
    L = ["\\begin{tabular}{cccccccc}", "\\toprule",
         "Fold & $t_{\\text{ódio}}$ & $t_{\\text{ofen}}$ & $\\alpha$ & $\\beta$ & $\\gamma$ & "
         "Época (V2) & Treino V2 (min) \\\\", "\\midrule"]
    for _, r in params.iterrows():
        beta = "desl." if r.beta > 1 else _n(r.beta, 2)
        gamma = "--" if r.beta > 1 else _n(r.gamma, 2)
        alpha = "desl." if r.alpha >= 1 else _n(r.alpha, 2)
        t1 = "argmax" if math.isnan(r.t_odio) else _n(r.t_odio, 2)
        t2 = "argmax" if math.isnan(r.t_ofen) else _n(r.t_ofen, 2)
        L.append(f"{int(r.fold) + 1} & {t1} & {t2} & {alpha} & {beta} & "
                 f"{gamma} & {_n(r.v2_melhor_epoca, 0)} & {_n(r.v2_tempo_min, 1)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_parametros.tex").write_text("\n".join(L), encoding="utf-8")

    # Tabela: F1 macro por base de origem
    piv = fonte_df.pivot(index="fonte", columns="versao", values="f1_macro")[VERSOES]
    fp = fonte_df.pivot(index="fonte", columns="versao", values="fp_odio")[VERSOES]
    n = fonte_df.groupby("fonte").n.first()
    L = ["\\begin{tabular}{lrccccc}", "\\toprule",
         "Base & $n$ & " + " & ".join(ROTULO[v] for v in VERSOES) + " \\\\", "\\midrule"]
    for s in piv.index:
        L.append(f"{s} & {_int(n[s])} & " + " & ".join(
            f"{_n(piv.loc[s, v])} ({_int(fp.loc[s, v])})" for v in VERSOES) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_por_fonte.tex").write_text("\n".join(L), encoding="utf-8")


def figuras(cfg, oof, por_fold):
    out = cfg.out_dir
    plt.rcParams.update({"font.size": 9, "font.family": "serif"})
    # matrizes de confusão
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
    axes = axes.ravel()
    axes[-1].axis("off")
    for ax, v in zip(axes, VERSOES):
        cm = confusion_matrix(oof.y, oof[f"pred_{v}"], labels=[0, 1, 2])
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n({100 * norm[i, j]:.1f}%)".replace(".", ","),
                        ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(3), NOMES_CLASSES)
        ax.set_yticks(range(3), NOMES_CLASSES)
        ax.set_title(ROTULO[v])
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
    fig.tight_layout()
    fig.savefig(out / "fig_matrizes_confusao.pdf", bbox_inches="tight")
    plt.close(fig)

    # F1 por classe e versão
    fig, ax = plt.subplots(figsize=(7, 3.2))
    larg = 0.16
    xs = np.arange(4)
    cores = ["#bdbdbd", "#969696", "#737373", "#525252", "#252525"]
    for i, v in enumerate(VERSOES):
        f = por_fold[por_fold.versao == v]
        med = [f.f1_macro.mean()] + [f[f"f1_{c}"].mean() for c in CHAVE_CLASSE]
        dp = [f.f1_macro.std(ddof=1)] + [f[f"f1_{c}"].std(ddof=1) for c in CHAVE_CLASSE]
        ax.bar(xs + (i - 2) * larg, med, larg, yerr=dp, capsize=2, label=ROTULO[v], color=cores[i])
    ax.set_xticks(xs, ["F1 macro", "F1 neutro", "F1 ofensivo", "F1 ódio"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Média nos folds")
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_f1_versoes.pdf", bbox_inches="tight")
    plt.close(fig)


def exportar_erros(cfg, oof):
    cols = ["fold", "source", "lang", "text", "y", "pred_v2", "pred_v3", "pred_v4",
            "s_v4_0", "s_v4_1", "s_v4_2", "grupo"]
    oof[(oof.pred_v4 == 2) & (oof.y != 2)][cols].to_csv(cfg.out_dir / "erros_v4_falso_odio.csv", index=False)
    oof[(oof.pred_v4 != 2) & (oof.y == 2)][cols].to_csv(cfg.out_dir / "erros_v4_odio_perdido.csv", index=False)
    oof[oof.pred_v2 != oof.pred_v1][cols].to_csv(cfg.out_dir / "mudancas_v1_para_v2.csv", index=False)
    oof[oof.pred_v3 != oof.pred_v2][cols].to_csv(cfg.out_dir / "mudancas_v2_para_v3.csv", index=False)
    oof[oof.pred_v4 != oof.pred_v3][cols].to_csv(cfg.out_dir / "mudancas_v3_para_v4.csv", index=False)


def avaliar_tudo(cfg: Config, df: pd.DataFrame, folds: dict):
    cfg.criar_pastas()
    df_stats = pd.read_csv(cfg.data_dir / "estatisticas_bases.csv")
    oof, params = montar_oof(cfg, df, folds)
    por_fold = tabela_por_fold(oof)
    por_fold.to_csv(cfg.out_dir / "metricas_por_fold.csv", index=False)
    comp = comparacoes(cfg, oof, por_fold)
    comp.to_csv(cfg.out_dir / "comparacoes_estatisticas.csv", index=False)
    fonte_df = por_fonte(oof)
    fonte_df.to_csv(cfg.out_dir / "metricas_por_fonte.csv", index=False)
    escrever_tabelas(cfg, df_stats, oof, por_fold, comp, params, fonte_df)
    M = escrever_macros(cfg, df_stats, oof, por_fold, comp, params, fonte_df)
    figuras(cfg, oof, por_fold)
    exportar_erros(cfg, oof)
    resumo = por_fold.groupby("versao")[["f1_macro", "f1_odio", "auc", "fp_odio"]].mean().loc[VERSOES]
    print(resumo.round(4))
    print(comp.round(4).to_string(index=False))
    return {"oof": oof, "params": params, "por_fold": por_fold, "comp": comp, "macros": M}
