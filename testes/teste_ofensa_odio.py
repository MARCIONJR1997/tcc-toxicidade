"""Teste com uma base que só tem ofensa e ódio (sem neutro), como uma coleta
de posts já filtrados por toxicidade. Usa dados SINTÉTICOS e o modelo
minúsculo criado por criar_dados_sinteticos.py.
Uso:  python testes/criar_dados_sinteticos.py /tmp/teste
      python testes/teste_ofensa_odio.py /tmp/teste
"""
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import Config
from pipeline import rodar_tudo

S = Path(sys.argv[1])
rng = random.Random(2)
frases = {"ofensa": ["seu lixo noob", "idiota inutil", "you suck noob", "stfu idiot", "joga mal seu burro"],
          "odio": ["volta pro fogão mulher", "macaco nao joga", "nordestino burro",
                   "go back to the kitchen woman"]}
(S / "ofensa_odio").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{"post": rng.choice(v) + f" {i}", "tipo": k} for k, v in frases.items()
              for i in range(150)]).to_csv(S / "ofensa_odio" / "posts.csv", index=False)

cfg = Config(base_dir=S / "exp_ofensa_odio", dados_brutos_dir=S / "ofensa_odio",
             usar_bases=[], usar_toxigen=False,
             bases_proprias={"posts": {"arquivo": "posts.csv", "col_texto": "post",
                                       "col_rotulo": "tipo", "mapa": {"ofensa": 1, "odio": 2}}},
             modelo=str(S / "tiny_xlmr"), max_epocas=8, lr=2e-3, paciencia_early_stopping=5,
             fp16=False, ghost_n_subconjuntos=20)
rodar_tudo(cfg, dir_tmp=S / "ckpt_ofensa_odio")
print("TESTE OFENSA X ÓDIO OK")
