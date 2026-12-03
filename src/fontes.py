"""
Leitura das bases originais e mapeamento de cada esquema de anotação para a
taxonomia unificada de três classes (0 = neutro, 1 = ofensivo, 2 = ódio).

Regra geral: lógica hierárquica do OLID-BR. Ofensa sem alvo ou dirigida a
indivíduo -> 1; ataque a grupo protegido (raça/etnia, gênero, orientação
sexual, religião, origem) -> 2. Em caso de dúvida, usa-se a classe menos grave.

Os nomes de colunas seguem a documentação de cada base. Cada função confere as
colunas e para com erro se alguma não existir.
"""
from __future__ import annotations

import glob
import os
import re
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from config import Config, NEUTRO, OFENSIVO, ODIO

COLS = ["text", "label", "source", "lang", "conv_id", "turn_idx", "rotulo_original"]


# utilitários
class ErroDeEsquema(RuntimeError):
    pass


def _achar_coluna(df: pd.DataFrame, candidatas: Iterable[str], base: str,
                  obrigatoria: bool = True) -> Optional[str]:
    lower = {c.lower().strip(): c for c in df.columns}
    for c in candidatas:
        if c.lower() in lower:
            return lower[c.lower()]
    if obrigatoria:
        raise ErroDeEsquema(
            f"[{base}] nenhuma das colunas {list(candidatas)} foi encontrada. "
            f"Colunas disponíveis: {list(df.columns)}. Ajuste o loader em fontes.py.")
    return None


_EXT = ("csv", "tsv", "parquet", "jsonl", "json", "xlsx")


def _listar(d: Path) -> list:
    """Arquivos de dados da pasta (ignora pastas com nome de arquivo e lixo do macOS)."""
    achados = (a for e in _EXT for a in glob.glob(str(d / "**" / f"*.{e}"), recursive=True))
    return sorted(a for a in achados if os.path.isfile(a) and "__MACOSX" not in a
                  and not os.path.basename(a).startswith("._"))


def _extrair_zips(cfg: Config, pasta: str, d: Path) -> Optional[Path]:
    """Descompacta os .zip da pasta da base (até 100 MB cada; arquivos maiores,
    como modelos salvos, são ignorados) numa pasta local fora do Drive."""
    zips = [z for z in glob.glob(str(d / "**" / "*.zip"), recursive=True)
            if os.path.getsize(z) < 100 * 1024 ** 2]
    if not zips:
        return None
    destino = Path("/tmp/tcc_bases_extraidas") / pasta
    if not destino.exists():
        destino.mkdir(parents=True)
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(destino / Path(z).stem)
        print(f"  [{pasta}] descompactado: {[os.path.basename(z) for z in zips]}")
    return destino


def _ler_local(cfg: Config, pasta: str, padrao: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Lê todos os csv/tsv/parquet/jsonl/json/xlsx da pasta da base (inclusive
    dentro de .zip). Se `padrao` for dado (expressão regular sobre o nome do
    arquivo) e algum arquivo casar, lê só esses."""
    d = cfg.raw_dir / cfg.pastas_bases.get(pasta, pasta)
    if not d.exists():
        return None
    arquivos = _listar(d)
    extraido = _extrair_zips(cfg, pasta, d)
    if extraido is not None:
        arquivos += _listar(extraido)
    if padrao:
        escolhidos = [a for a in arquivos if re.search(padrao, os.path.basename(a), re.I)]
        arquivos = escolhidos or arquivos
    if not arquivos:
        return None
    partes = []
    for a in arquivos:
        ext = Path(a).suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(a)
        elif ext == ".tsv":
            df = pd.read_csv(a, sep="\t")
        elif ext == ".parquet":
            df = pd.read_parquet(a)
        elif ext == ".jsonl":
            df = pd.read_json(a, lines=True)
        elif ext == ".json":
            try:
                df = pd.read_json(a)
            except ValueError:
                df = pd.read_json(a, lines=True)
        else:
            df = pd.read_excel(a)
        df["__arquivo"] = os.path.basename(a)
        partes.append(df)
    print(f"  [{pasta}] lido de arquivos locais: {[os.path.basename(a) for a in arquivos]}")
    return pd.concat(partes, ignore_index=True)


def _ler_hf(repo: str, config_name: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Carrega todas as divisões de uma base do Hugging Face Hub."""
    try:
        from datasets import load_dataset
    except ImportError:
        return None
    tentativas = [dict(), dict(revision="refs/convert/parquet")]
    for extra in tentativas:
        try:
            ds = load_dataset(repo, config_name, **extra) if config_name else \
                load_dataset(repo, **extra)
            partes = []
            for split in ds.keys():
                df = ds[split].to_pandas()
                df["__arquivo"] = f"hf:{repo}:{split}"
                partes.append(df)
            print(f"  [{repo}] carregado do Hugging Face ({list(ds.keys())})")
            return pd.concat(partes, ignore_index=True)
        except Exception as e:  # noqa: BLE001
            ultimo = e
    print(f"  [{repo}] não foi possível carregar do HF: {type(ultimo).__name__}: {ultimo}")
    return None


def _carregar(cfg: Config, pasta: str, repo: Optional[str] = None,
              config_name: Optional[str] = None, padrao: Optional[str] = None) -> pd.DataFrame:
    df = _ler_local(cfg, pasta, padrao)
    if df is None and repo:
        df = _ler_hf(repo, config_name)
    if df is None:
        raise FileNotFoundError(
            f"Base '{pasta}' não encontrada. Coloque os arquivos em "
            f"{cfg.raw_dir / cfg.pastas_bases.get(pasta, pasta)}/ (ver README, seção 'Bases de dados').")
    return df


def _verdadeiro(s: pd.Series) -> pd.Series:
    """Converte colunas booleanas heterogêneas (True/'1'/'yes'/1.0) em bool."""
    if s.dtype == bool:
        return s
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0) > 0
    return s.astype(str).str.strip().str.lower().isin(
        ["1", "true", "yes", "sim", "y", "t", "1.0"])


def _saida(df: pd.DataFrame, text, label, source, lang, rot_orig,
           conv_id=None, turn_idx=None) -> pd.DataFrame:
    out = pd.DataFrame({
        "text": text.astype(str).values,
        "label": np.asarray(label, dtype=int),
        "source": source,
        "lang": lang,
        "conv_id": conv_id.values if conv_id is not None else None,
        "turn_idx": turn_idx.values if turn_idx is not None else np.nan,
        "rotulo_original": rot_orig.astype(str).values,
    })
    out = out[out["label"] >= 0]           # -1 = descartado por ambiguidade
    return out[COLS].reset_index(drop=True)


# bases em português
# Categorias consideradas "grupo protegido".
def carregar_olid_br(cfg: Config) -> pd.DataFrame:
    """OLID-BR (Trajano; Bordini; Vieira, 2023).
    NOT -> 0; OFF dirigida a grupo (GRP) com categoria identitária -> 2;
    demais OFF -> 1."""
    df = _carregar(cfg, "olid_br", "dougtrajano/olid-br")
    t = _achar_coluna(df, ["text", "texto"], "olid_br")
    off = _achar_coluna(df, ["is_offensive"], "olid_br")
    tipo = _achar_coluna(df, ["targeted_type"], "olid_br")
    # O pacote do OLID-BR traz, além de train/test.csv, arquivos de metadados e
    # JSONs com anotações por anotador (sem rótulo agregado). Ficam só as linhas
    # com texto e rótulo agregado, sem repetição de id.
    df = df[df[t].notna() & df[off].notna()]
    if "id" in df.columns:
        df = df.drop_duplicates(subset="id")
    ident = [c for c in ["racism", "lgbtqphobia", "sexism", "xenophobia",
                         "religious_intolerance"] if c in df.columns]
    if not ident:
        raise ErroDeEsquema(f"[olid_br] categorias identitárias ausentes: {list(df.columns)}")
    ofensivo = df[off].astype(str).str.upper().eq("OFF")
    grupo = df[tipo].astype(str).str.upper().eq("GRP")
    identitario = np.column_stack([_verdadeiro(df[c]) for c in ident]).any(axis=1)
    y = np.where(~ofensivo, NEUTRO, np.where(grupo & identitario, ODIO, OFENSIVO))
    rot = df[off].astype(object).fillna("-").astype(str) + "|" + \
        df[tipo].astype(object).fillna("-").astype(str)
    return _saida(df, df[t], y, "OLID-BR", "pt", rot)


def carregar_hatebr(cfg: Config) -> pd.DataFrame:
    """HateBR (Vargas et al., 2022). Não ofensivo -> 0; ofensivo com categoria de
    ódio contra grupo protegido -> 2; demais ofensivos -> 1.
    'partyism', 'apology_for_the_dictatorship' e 'fatphobia' não entram como ódio
    por não corresponderem aos grupos protegidos considerados."""
    df = _carregar(cfg, "hatebr", "ruanchaves/hatebr")
    df = df[~df["__arquivo"].str.contains("Xplain|concordancia|Kappa", case=False, regex=True)]
    t = _achar_coluna(df, ["instagram_comments", "comentario", "text", "comment"], "hatebr")
    off = _achar_coluna(df, ["offensive_language", "label_final", "offensive_label", "offensive"], "hatebr")
    df = df[df[t].notna() & df[off].notna()]
    ident = [c for c in ["antisemitism", "homophobia", "racism", "religious_intolerance",
                         "sexism", "xenophobia"] if c in df.columns]
    ofensivo = _verdadeiro(df[off])
    if ident:
        odio = np.column_stack([_verdadeiro(df[c]) for c in ident]).any(axis=1)
    else:
        # A versão distribuída atualmente só traz o rótulo binário; as categorias
        # de ódio da versão 1.0 não estão mais disponíveis. Sem elas, todo
        # ofensivo vai para a classe 1 (escolha conservadora).
        print("  [hatebr] versão com rótulo binário (sem categorias de ódio): "
              "ofensivos -> classe 1.")
        odio = np.zeros(len(df), dtype=bool)
    y = np.where(~ofensivo, NEUTRO, np.where(odio, ODIO, OFENSIVO))
    rot = df[off].astype(object).fillna("-").astype(str).values + "|odio=" + \
        pd.Series(odio).astype(str).values
    rot = pd.Series(rot)
    return _saida(df, df[t], y, "HateBR", "pt", rot)


def carregar_told_br(cfg: Config) -> pd.DataFrame:
    """ToLD-Br (Leite et al., 2020), versão multirrótulo: cada categoria traz o nº
    de anotadores (0-3) que a marcaram. Categoria positiva = maioria (>=2).
    homofobia/racismo/misoginia/xenofobia -> 2; insulto/obscenidade -> 1;
    nenhum voto -> 0; votos sem maioria em nenhuma categoria -> descartado."""
    df = _carregar(cfg, "told_br", "JAugusto97/told-br", "multilabel",
                   padrao=r"^told-br\.csv$")
    t = _achar_coluna(df, ["text", "texto"], "told_br")
    odio_c = [c for c in ["homophobia", "racism", "misogyny", "xenophobia"] if c in df.columns]
    ofen_c = [c for c in ["insult", "obscene"] if c in df.columns]
    if len(odio_c) < 4 or len(ofen_c) < 2:
        raise ErroDeEsquema(f"[told_br] esperava as 6 categorias; achei {list(df.columns)}")
    votos = df[odio_c + ofen_c].apply(pd.to_numeric, errors="coerce").fillna(0)
    odio = (votos[odio_c] >= 2).any(axis=1)
    ofen = (votos[ofen_c] >= 2).any(axis=1)
    nenhum = votos.sum(axis=1) == 0
    y = np.where(odio, ODIO, np.where(ofen, OFENSIVO, np.where(nenhum, NEUTRO, -1)))
    rot = votos.astype(int).astype(str).agg("-".join, axis=1)
    return _saida(df, df[t], y, "ToLD-Br", "pt", rot)


def carregar_hlphsd(cfg: Config) -> pd.DataFrame:
    """HLPHSD (Fortuna et al., 2019). Rótulo binário ódio/não-ódio:
    ódio -> 2; não-ódio -> 0 (se cfg.hlphsd_manter_nao_odio) ou descartado."""
    df = _carregar(cfg, "hlphsd", "hate_speech_portuguese")
    t = _achar_coluna(df, ["text", "texto", "tweet"], "hlphsd")
    lab = _achar_coluna(df, ["label", "hatespeech_comb", "hate_speech"], "hlphsd")
    df = df[df[t].notna() & df[lab].notna()]   # descarta o arquivo hierárquico e o de grafo
    v = df[lab]
    if not pd.api.types.is_numeric_dtype(v):
        v = v.astype(str).str.lower().map(
            {"1": 1, "hate": 1, "true": 1, "0": 0, "no-hate": 0, "non-hate": 0, "false": 0})
    odio = v.fillna(-1).astype(int)
    if not set(odio.unique()) <= {0, 1}:
        raise ErroDeEsquema(f"[hlphsd] valores inesperados em '{lab}': {df[lab].unique()[:10]}")
    y = np.where(odio == 1, ODIO, NEUTRO if cfg.hlphsd_manter_nao_odio else -1)
    return _saida(df, df[t], y, "HLPHSD", "pt", df[lab])


def carregar_hedos(cfg: Config) -> pd.DataFrame:
    """HEDOS (Lima et al., 2024), corpus de xenofobia. Distribuído fora do HF:
    arquivo em dados_brutos/hedos/. Rótulos textuais contendo
    'hate'/'ódio'/'xeno' -> 2; 'ofens'/'offens' -> 1; 'normal'/'neutro'/'none'/
    '0'/'false' -> 0. Qualquer valor não reconhecido interrompe a execução."""
    df = _carregar(cfg, "hedos")
    t = _achar_coluna(df, ["text", "texto", "comment", "comentario", "tweet"], "hedos")
    lab = _achar_coluna(df, ["final_label", "label", "rotulo", "class", "classe", "hate", "xenofobia"], "hedos")

    def mapa(v):
        s = str(v).strip().lower()
        # negações primeiro: "non-hate", "não ódio" etc. não podem cair em ódio
        if s.startswith(("non", "no ", "no-", "not", "não", "nao", "sem ")):
            return NEUTRO
        if s in {"lixo", "trash"}:          # ininteligível ou outra língua
            return -1
        if s in {"toxic", "tóxico", "toxico"}:
            # Lima et al. (2024): "no contexto da anotação, o rótulo 'tóxico'
            # indica um discurso de ódio" (ataque a grupos étnicos, religiosos,
            # de gênero ou outros).
            return ODIO
        if any(k in s for k in ["hate", "ódio", "odio", "xeno"]) or s in {"1", "true", "1.0"}:
            return ODIO
        if any(k in s for k in ["ofens", "offens"]):
            return OFENSIVO
        if s in {"0", "false", "normal", "neutro", "none", "não", "nao", "no", "0.0"}:
            return NEUTRO
        return None
    y = df[lab].map(mapa)
    if y.isna().any():
        raise ErroDeEsquema(
            f"[hedos] valores de rótulo não mapeados: {df.loc[y.isna(), lab].unique()[:10]}. "
            f"Edite carregar_hedos() com o esquema real da base.")
    return _saida(df, df[t], y.astype(int), "HEDOS", "pt", df[lab])  # -1 é descartado em _saida


# bases de jogos (inglês)
MAPA_GAMETOX = {
    "non-toxic": NEUTRO, "non toxic": NEUTRO, "nontoxic": NEUTRO, "not toxic": NEUTRO,
    "none": NEUTRO, "neutral": NEUTRO,
    "insults and flaming": OFENSIVO, "insults & flaming": OFENSIVO,
    "other offensive texts": OFENSIVO, "other offensive": OFENSIVO,
    "threats": OFENSIVO,                    # ameaça a indivíduo: conservador
    "hate and harassment": ODIO, "hate & harassment": ODIO,
    "extremism": ODIO,
}


def carregar_gametox(cfg: Config) -> pd.DataFrame:
    """GameTox (Naseem et al., 2025), chat de World of Tanks. Arquivo em
    dados_brutos/gametox/. Mapeamento em MAPA_GAMETOX (ameaça -> ofensivo, por
    não trazer, por definição, um alvo coletivo)."""
    df = _carregar(cfg, "gametox")
    t = _achar_coluna(df, ["message", "text", "chat", "sentence", "utterance"], "gametox")
    lab = _achar_coluna(df, ["label", "class", "category", "intent", "toxicity"], "gametox")
    # o repositório traz train.csv/val.csv (texto + rótulo) e arquivos auxiliares
    # (*_index_text, *_index_label, test sem rótulo): fica só o que tem os dois
    df = df[df[t].notna() & df[lab].notna()]
    chave = [c for c in ["index", t] if c in df.columns]
    df = df.drop_duplicates(subset=chave)
    if pd.api.types.is_numeric_dtype(df[lab]):
        # Códigos numéricos na ordem de frequência da Tabela 2 de Naseem et al.
        # (2025): 0 não tóxico, 1 insultos, 2 outros ofensivos, 3 ódio e
        # assédio, 4 ameaças, 5 extremismo.
        s = df[lab].astype(int).map({0: "non-toxic", 1: "insults and flaming",
                                     2: "other offensive texts", 3: "hate and harassment",
                                     4: "threats", 5: "extremism"}).fillna("?")
    else:
        s = df[lab].astype(str).str.strip().str.lower().str.replace("_", " ")
    y = s.map(MAPA_GAMETOX)
    if y.isna().any():
        raise ErroDeEsquema(
            f"[gametox] rótulos não mapeados: {s[y.isna()].unique()[:10]}. "
            "Se forem números, consulte o artigo/README da base e adicione-os a MAPA_GAMETOX.")
    return _saida(df, df[t], y.astype(int), "GameTox", "en", s)


def carregar_conda(cfg: Config) -> pd.DataFrame:
    """CONDA (Weld et al., 2021), chat de Dota 2 com histórico.
    intentClass: E (tóxico explícito) e I (tóxico implícito) -> 1;
    A (ação) e O (outro) -> 0. O CONDA não anota ódio a grupos; por isso
    nenhuma mensagem dele vai para a classe 2 (escolha conservadora).
    Mantém conversationId e ordem, usados pela V4."""
    df = _carregar(cfg, "conda")
    t = _achar_coluna(df, ["utterance", "text"], "conda")
    lab = _achar_coluna(df, ["intentClass", "intent_class", "intent"], "conda")
    conv = _achar_coluna(df, ["conversationId", "conversation_id"], "conda")
    match = _achar_coluna(df, ["matchId", "match_id"], "conda", obrigatoria=False)
    tempo = _achar_coluna(df, ["chatTime", "chat_time", "time"], "conda", obrigatoria=False)
    df = df[df[lab].notna() & df[t].notna()].copy()     # divisão de teste sem rótulo
    df["__ordem"] = np.arange(len(df))
    chave = (df[match].astype(str) + "_" if match else "") + df[conv].astype(str)
    df["__conv"] = "conda_" + chave
    ordem = [c for c in ["__conv", tempo, "__ordem"] if c]
    df = df.sort_values(ordem).reset_index(drop=True)
    df["__turno"] = df.groupby("__conv").cumcount()
    s = df[lab].astype(str).str.strip().str.upper()
    y = s.map({"E": OFENSIVO, "I": OFENSIVO, "A": NEUTRO, "O": NEUTRO})
    if y.isna().any():
        raise ErroDeEsquema(f"[conda] intentClass inesperado: {s[y.isna()].unique()[:10]}")
    return _saida(df, df[t], y.astype(int), "CONDA", "en", s,
                  conv_id=df["__conv"], turn_idx=df["__turno"])


# aumento sintético
def carregar_toxigen(cfg: Config) -> pd.DataFrame:
    """ToxiGen (Hartvigsen et al., 2022), subconjunto com anotação humana.
    Só entram textos com toxicidade humana >= cfg.toxigen_min_toxicidade, como
    classe 2. Base 'gated' no HF: exige aceitar os termos e fazer login."""
    df = _ler_local(cfg, "toxigen", padrao=r"annotated")
    if df is None:
        df = _ler_hf("toxigen/toxigen-data", "annotated")
    if df is None:
        raise FileNotFoundError("ToxiGen indisponível (aceite os termos no HF e rode "
                                "huggingface_hub.login(), ou salve em dados_brutos/toxigen/).")
    t = _achar_coluna(df, ["text", "generation"], "toxigen")
    tox = _achar_coluna(df, ["toxicity_human", "toxicity_ai"], "toxigen")
    grupo = _achar_coluna(df, ["target_group", "group"], "toxigen", obrigatoria=False)
    df = df[pd.to_numeric(df[tox], errors="coerce") >= cfg.toxigen_min_toxicidade]
    rot = df[grupo].astype(str) if grupo else df[tox].astype(str)
    return _saida(df, df[t], np.full(len(df), ODIO), "ToxiGen", "en", rot)


LOADERS = {
    "olid_br": carregar_olid_br,
    "hatebr": carregar_hatebr,
    "told_br": carregar_told_br,
    "hlphsd": carregar_hlphsd,
    "hedos": carregar_hedos,
    "gametox": carregar_gametox,
    "conda": carregar_conda,
}


# base própria
def _ler_arquivo(caminho: Path, sep: Optional[str] = None) -> pd.DataFrame:
    ext = caminho.suffix.lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(caminho, sep=sep or ",")
    if ext == ".tsv":
        return pd.read_csv(caminho, sep=sep or "\t")
    if ext == ".parquet":
        return pd.read_parquet(caminho)
    if ext == ".jsonl":
        return pd.read_json(caminho, lines=True)
    if ext == ".json":
        return pd.read_json(caminho)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(caminho)
    raise ValueError(f"Formato não suportado: {caminho.name}")


def carregar_base_propria(cfg: Config, nome: str) -> pd.DataFrame:
    """Lê uma base descrita em cfg.bases_proprias[nome].

    Campos:
      arquivo       caminho do arquivo (absoluto ou relativo a raw_dir)
      col_texto     coluna com a mensagem (padrão "text")
      col_rotulo    coluna com o rótulo (padrão "label")
      mapa          dicionário rótulo original -> 0/1/2; rótulos fora do mapa
                    são descartados. Sem mapa, o rótulo já deve ser 0, 1 ou 2.
      idioma        código do idioma, usado só nos relatórios (padrão "pt")
      col_conversa  coluna com o id da conversa (opcional, ativa a regra R2)
      col_turno     coluna com a ordem da mensagem na conversa (opcional)
      sep           separador, para arquivos de texto com separador diferente
    """
    spec = cfg.bases_proprias[nome]
    caminho = Path(spec["arquivo"])
    if not caminho.is_absolute():
        caminho = cfg.raw_dir / caminho
    df = _ler_arquivo(caminho, spec.get("sep"))
    t = _achar_coluna(df, [spec.get("col_texto", "text")], nome)
    lab = _achar_coluna(df, [spec.get("col_rotulo", "label")], nome)
    df = df[df[t].notna() & df[lab].notna()].copy()
    mapa = spec.get("mapa")
    if mapa:
        chaves = {str(k).strip().lower(): int(v) for k, v in mapa.items()}
        y = df[lab].astype(str).str.strip().str.lower().map(chaves).fillna(-1).astype(int)
    else:
        y = pd.to_numeric(df[lab], errors="coerce").fillna(-1).astype(int)
        invalidos = ~y.isin([NEUTRO, OFENSIVO, ODIO, -1])
        if invalidos.any():
            raise ErroDeEsquema(f"[{nome}] rótulos fora de 0/1/2 sem 'mapa': "
                                f"{sorted(df.loc[invalidos, lab].astype(str).unique())[:10]}")
    conv = spec.get("col_conversa")
    turno = spec.get("col_turno")
    conv_id = (nome + ":" + df[conv].astype(str)) if conv else None
    turn_idx = df[turno] if (conv and turno) else (df.groupby(df[conv]).cumcount() if conv else None)
    return _saida(df, df[t], y.values, nome, spec.get("idioma", "pt"), df[lab],
                  conv_id=conv_id, turn_idx=turn_idx)
