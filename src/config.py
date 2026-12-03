"""
Configuração central do experimento.

Tudo o que muda o resultado (sementes, hiperparâmetros, caminhos, limites de
amostragem) fica aqui, para que as quatro versões do sistema (V1-V4) rodem
sob exatamente o mesmo protocolo.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# Rótulos unificados (taxonomia derivada do OLID-BR)
NEUTRO, OFENSIVO, ODIO = 0, 1, 2
NOMES_CLASSES = ["neutro", "ofensivo", "ódio"]


@dataclass
class Config:
    # caminhos
    # No Colab, BASE_DIR aponta para uma pasta do Google Drive, de modo que as
    # predições de cada fold sobrevivam a uma queda de sessão.
    base_dir: Path = Path("/content/drive/MyDrive/tcc-toxicidade/experimento")

    # Pasta onde estão as bases originais. Se None, usa base_dir/dados_brutos.
    dados_brutos_dir: Optional[Path] = None
    # Nome da subpasta de cada base dentro de dados_brutos_dir (quando o nome
    # da pasta no Drive for diferente do nome interno da base).
    pastas_bases: Dict[str, str] = field(default_factory=dict)

    @property
    def raw_dir(self) -> Path:       # arquivos baixados manualmente
        return Path(self.dados_brutos_dir) if self.dados_brutos_dir else self.base_dir / "dados_brutos"

    @property
    def data_dir(self) -> Path:      # base unificada + folds
        return self.base_dir / "dados_processados"

    @property
    def preds_dir(self) -> Path:     # probabilidades out-of-fold de cada versão
        return self.base_dir / "predicoes"

    @property
    def out_dir(self) -> Path:       # tabelas, figuras e macros LaTeX
        return self.base_dir / "resultados"

    # bases
    usar_bases: List[str] = field(default_factory=lambda: [
        "olid_br", "hatebr", "told_br", "hlphsd", "hedos", "gametox", "conda",
    ])
    # Bases próprias, em qualquer formato tabular (ver README, "Usar com outra
    # base"). Cada entrada: nome -> {"arquivo", "col_texto", "col_rotulo",
    # "mapa" (opcional), "idioma", "col_conversa" e "col_turno" (opcionais)}.
    bases_proprias: Dict[str, dict] = field(default_factory=dict)
    # ToxiGen entra só como reforço sintético da classe ódio, e só no TREINO
    # de cada fold (nunca em validação ou teste).
    usar_toxigen: bool = True
    toxigen_min_toxicidade: float = 4.0     # escala 1-5 de anotação humana
    toxigen_razao_max: float = 0.5          # no máx. 50% do nº de ódio humano do fold

    # Limite opcional de mensagens NEUTRAS por base. O padrão é None (nenhum
    # descarte), já que o trabalho não usa undersampling.
    max_neutros_por_base: Optional[int] = None

    # HLPHSD só anota ódio/não-ódio; "não-ódio" pode conter ofensa. Com True, os
    # não-ódio entram como neutro (ruído assumido, ver ameaças à validade).
    hlphsd_manter_nao_odio: bool = True

    # protocolo
    seed: int = 42
    n_folds: int = 5                    # validação cruzada estratificada
    frac_validacao_interna: float = 0.10  # parte do treino de cada fold usada
                                          # p/ early stopping, limiar e regras

    # modelo
    modelo: str = "xlm-roberta-base"
    max_len: int = 128
    lr: float = 2.5e-5                  # Frediani (2024)
    weight_decay: float = 0.01          # Frediani (2024)
    batch_size: int = 16                # Frediani (2024)
    max_epocas: int = 5                 # Frediani (2024)
    paciencia_early_stopping: int = 2   # Trajano (2023)
    # Função de perda: focal loss (Song; Huang; Xiao, 2021) com os pesos de
    # classe de Trajano, Bordini e Vieira (2023) no papel de alpha.
    # "ce_ponderada" = entropia cruzada ponderada, sem o termo focal.
    perda: str = "focal"
    gamma_focal: float = 2.0            # valor usado por Song, Huang e Xiao (2021)
    warmup_ratio: float = 0.1
    fp16: bool = True
    salvar_modelo_fold0: bool = True    # p/ o protótipo de demonstração

    # V3
    grade_limiares: List[float] = field(
        default_factory=lambda: [round(0.05 * i, 2) for i in range(1, 20)])
    ghost_n_subconjuntos: int = 100     # Esposito et al. (2021)
    ghost_frac_subconjunto: float = 0.20

    # V4
    janela_contexto: int = 3            # mensagens anteriores da mesma conversa
    grade_alpha: List[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])
    grade_beta: List[float] = field(default_factory=lambda: [0.2, 0.3, 0.4, 1.01])
    grade_gamma: List[float] = field(default_factory=lambda: [0.5, 0.7, 0.9])

    # avaliação
    n_bootstrap: int = 1000
    smoke_test: bool = False            # True = roda tudo com amostra mínima

    def criar_pastas(self):
        for p in [self.raw_dir, self.data_dir, self.preds_dir, self.out_dir]:
            p.mkdir(parents=True, exist_ok=True)
