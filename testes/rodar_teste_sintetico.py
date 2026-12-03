"""Teste de ponta a ponta com dados SINTÉTICOS e um modelo minúsculo aleatório.
Serve só para verificar que o código roda (não gera nenhum resultado do TCC).
Uso:  python testes/criar_dados_sinteticos.py /tmp/teste
      python testes/rodar_teste_sintetico.py /tmp/teste
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import Config
from pipeline import rodar_tudo
S = Path(sys.argv[1])
cfg = Config(base_dir=S, modelo=str(S / "tiny_xlmr"), max_epocas=15, lr=2e-3,
             paciencia_early_stopping=5, batch_size=16, fp16=False,
             ghost_n_subconjuntos=20)
rodar_tudo(cfg, dir_tmp=S / "ckpt")
print("TESTE SINTÉTICO OK")
