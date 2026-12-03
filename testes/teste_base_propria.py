"""Teste do uso com outra base: treina e avalia V1-V4 só com uma base própria
(arquivo CSV com rótulos em texto) e depois aplica o modelo salvo a um arquivo
novo com classificar.py. Usa dados SINTÉTICOS e o modelo minúsculo criado por
criar_dados_sinteticos.py.
Uso:  python testes/criar_dados_sinteticos.py /tmp/teste
      python testes/teste_base_propria.py /tmp/teste
"""
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from config import Config
from pipeline import rodar_tudo

S = Path(sys.argv[1])
rng = random.Random(1)
frases = {
    "normal": ["bom jogo pessoal", "vamos pro bomb b", "gg wp", "push mid", "need heal", "compra smoke"],
    "insulto": ["seu lixo noob", "joga muito mal seu burro", "idiota inutil", "you suck noob", "stfu idiot"],
    "odio": ["volta pro fogão mulher", "macaco nao joga", "nordestino burro", "go back to the kitchen woman"],
}
linhas = [{"mensagem": rng.choice(v) + f" {i}", "classe": k} for k, v in frases.items() for i in range(150)]
(S / "propria").mkdir(parents=True, exist_ok=True)
pd.DataFrame(linhas).to_csv(S / "propria" / "minha_base.csv", index=False)

base = S / "exp_propria"
cfg = Config(base_dir=base, dados_brutos_dir=S / "propria", usar_bases=[], usar_toxigen=False,
             bases_proprias={"minha_base": {"arquivo": "minha_base.csv", "col_texto": "mensagem",
                                            "col_rotulo": "classe", "idioma": "pt",
                                            "mapa": {"normal": 0, "insulto": 1, "odio": 2}}},
             modelo=str(S / "tiny_xlmr"), max_epocas=10, lr=2e-3, paciencia_early_stopping=5,
             fp16=False, ghost_n_subconjuntos=20)
rodar_tudo(cfg, dir_tmp=S / "ckpt_propria")

r = subprocess.run([sys.executable, str(RAIZ / "src" / "classificar.py"),
                    "--modelo", str(base / "modelo_v2_fold0"),
                    "--parametros", str(cfg.out_dir / "parametros_por_fold.csv"),
                    "--entrada", str(S / "propria" / "minha_base.csv"),
                    "--col-texto", "mensagem", "--col-rotulo", "classe",
                    "--mapa", '{"normal": 0, "insulto": 1, "odio": 2}',
                    "--saida", str(S / "predicoes_propria.csv")], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert r.returncode == 0
print("TESTE BASE PRÓPRIA OK")
