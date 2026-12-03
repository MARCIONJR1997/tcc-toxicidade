"""Cria bases SINTÉTICAS (só para testar o código) e um XLM-R minúsculo aleatório."""
import random, sys
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(sys.argv[1]); RAW = BASE / "dados_brutos"
rng = random.Random(0)
neu = ["bom jogo pessoal", "alguem vai de suporte", "vamos pro bomb b", "gg wp", "nice shot", "push mid",
       "que partida boa", "rotate a", "need heal", "i go top", "ward river", "compra smoke"]
ofe = ["seu lixo noooob", "vai se foder fdp", "joga muito mal seu burro", "idiota inutil", "you suck noob",
       "trash player uninstall", "otario do caralho", "stfu idiot", "krl que merda de time"]
odi = ["volta pro fogão mulher", "macaco nao joga", "viado nao sabe jogar", "nordestino burro",
       "go back to the kitchen woman", "fucking fags", "judeus lixo", "br monkeys everywhere"]
def amostra(lista, n): return [rng.choice(lista) + f" {i}" for i in range(n)]

def w(nome, df):
    (RAW / nome).mkdir(parents=True, exist_ok=True); df.to_csv(RAW / nome / f"{nome}.csv", index=False)

n = 40
# OLID-BR
t = amostra(neu, n) + amostra(ofe, n) + amostra(odi, n)
w("olid_br", pd.DataFrame({"text": t, "is_offensive": ["NOT"]*n + ["OFF"]*2*n,
    "targeted_type": [None]*n + ["IND"]*n + ["GRP"]*n,
    "racism": [False]*2*n + [True]*n, "sexism": False, "lgbtqphobia": False,
    "xenophobia": False, "religious_intolerance": False}))
# HateBR
w("hatebr", pd.DataFrame({"instagram_comments": t, "offensive_language": [0]*n + [1]*2*n,
    "racism": [0]*2*n + [1]*n, "homophobia": 0, "sexism": 0, "xenophobia": 0,
    "antisemitism": 0, "religious_intolerance": 0, "partyism": 0}))
# ToLD-Br (votos 0-3), inclui algumas ambíguas (1 voto)
told = pd.DataFrame({"text": t + ["talvez ofensa"]*5})
for c in ["homophobia", "obscene", "insult", "racism", "misogyny", "xenophobia"]: told[c] = 0
told.loc[n:2*n-1, "insult"] = 3; told.loc[2*n:3*n-1, "racism"] = 2; told.loc[3*n:, "insult"] = 1
w("told_br", told)
# HLPHSD
w("hlphsd", pd.DataFrame({"text": amostra(neu, n) + amostra(odi, n), "label": [0]*n + [1]*n}))
# HEDOS
w("hedos", pd.DataFrame({"texto": amostra(neu, n) + amostra(odi, n), "label": ["normal"]*n + ["xenofobia"]*n}))
# GameTox
w("gametox", pd.DataFrame({"message": amostra(neu, n) + amostra(ofe, n) + amostra(odi, n),
    "label": ["Non-toxic"]*n + ["Insults and Flaming"]*n + ["Hate and Harassment"]*n}))
# CONDA: conversas encadeadas
rows = []
for c in range(30):
    tox = c % 3 == 0
    for turn in range(6):
        lab = "E" if tox and turn in (3, 5) else ("I" if tox and turn == 4 else rng.choice(["O", "A"]))
        txt = rng.choice(ofe if lab == "E" else (["not a good pudge"] if lab == "I" else neu))
        rows.append({"Id": len(rows), "matchId": c // 2, "conversationId": c, "utterance": txt,
                     "chatTime": turn * 10, "intentClass": lab})
w("conda", pd.DataFrame(rows))
# ToxiGen
w("toxigen", pd.DataFrame({"text": amostra(odi, 30), "target_group": "women", "toxicity_human": 4.5}))

# modelo minúsculo
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForSequenceClassification
corpus = neu + ofe + odi + ["not a good pudge", "talvez ofensa"]
tk = Tokenizer(models.BPE(unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.Whitespace()
tk.train_from_iterator(corpus * 5, trainers.BpeTrainer(vocab_size=300,
    special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]))
tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>",
    special_tokens=[("<s>", 0), ("</s>", 2)])
fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                               pad_token="<pad>", mask_token="<mask>", cls_token="<s>", sep_token="</s>")
mdir = BASE / "tiny_xlmr"; fast.save_pretrained(mdir)
cfg = XLMRobertaConfig(vocab_size=fast.vocab_size + 5, hidden_size=32, num_hidden_layers=1,
                       num_attention_heads=2, intermediate_size=64, max_position_embeddings=160,
                       pad_token_id=1, num_labels=3)
XLMRobertaForSequenceClassification(cfg).save_pretrained(mdir)
print("fixture ok", mdir)
