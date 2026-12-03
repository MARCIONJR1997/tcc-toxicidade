"""
Pré-processamento conservador da V2.

Princípio: normalizar só o que não carrega sentido ofensivo. Não se remove
pontuação, stopwords, emojis nem se faz lematização/stemming, porque Bou et
al. (2023) observaram queda de quase 7% no F1 com limpeza agressiva. Acentos
também são mantidos (apenas normalização Unicode NFC), pois o tokenizador de
subpalavras do XLM-RoBERTa já os trata.

Passos, na ordem:
  1. Unicode NFC e remoção de caracteres de controle/largura zero;
  2. menções de usuário -> "@user" (o GameTox já anonimiza assim);
  3. URLs -> "http";
  4. minúsculas;
  5. repetições de 3+ caracteres iguais reduzidas a 2 ("nooooob" -> "noob",
     "kkkkkk" -> "kk");
  6. normalização de um pequeno dicionário de abreviações/gírias de jogo para
     uma forma canônica (ex.: "fdp", "f.d.p" -> "filho da puta");
  7. espaços múltiplos -> um espaço.
"""
import re
import unicodedata

_RE_CTRL = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RE_USER = re.compile(r"(?<!\w)@\w+")
_RE_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_RE_REPET = re.compile(r"(.)\1{2,}", re.DOTALL)
_RE_ESPACO = re.compile(r"\s+")

# Dicionário deliberadamente pequeno: só variantes gráficas inequívocas.
# A chave é uma expressão regular aplicada com fronteira de palavra.
GIRIAS = {
    r"f\.?d\.?p\.?": "filho da puta",
    r"v\.?s\.?f\.?": "vai se foder",
    r"t\.?n\.?c\.?": "tomar no cu",
    r"p\.?q\.?p\.?": "puta que pariu",
    r"krl+|krlh+|caraio": "caralho",
    r"porra+|poha+": "porra",
    r"vtnc": "vai tomar no cu",
    r"n00b|nub|newb|noob": "noob",
    r"lix0": "lixo",
    r"ez+": "easy",
    r"stfu": "shut the fuck up",
    r"kys": "kill yourself",
    r"wtf": "what the fuck",
}
_RE_GIRIAS = [(re.compile(rf"(?<!\w)(?:{k})(?!\w)", re.IGNORECASE), v) for k, v in GIRIAS.items()]


def normalizar(texto: str) -> str:
    if texto is None:
        return ""
    s = unicodedata.normalize("NFC", str(texto))
    s = _RE_CTRL.sub("", s)
    s = _RE_USER.sub("@user", s)
    s = _RE_URL.sub("http", s)
    s = s.lower()
    s = _RE_REPET.sub(r"\1\1", s)
    for rx, rep in _RE_GIRIAS:
        s = rx.sub(rep, s)
    s = _RE_ESPACO.sub(" ", s).strip()
    return s


def texto_bruto(texto: str) -> str:
    """Entrada da V1: apenas garante string e remove espaços das pontas."""
    return "" if texto is None else str(texto).strip()
