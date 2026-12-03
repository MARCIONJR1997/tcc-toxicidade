# Detecção de toxicidade em chats de jogos online (XLM-RoBERTa)

Código do Trabalho de Conclusão de Curso "Detecção de toxicidade com diferenciação entre
linguagem ofensiva e discurso de ódio utilizando XLM-RoBERTa: um estudo multilíngue para
chats de jogos online" (Engenharia de Computação, UEMG, Unidade Divinópolis, 2026).

O sistema classifica mensagens em três classes (0 = neutro, 1 = ofensivo, 2 = discurso de ódio)
e é avaliado em quatro versões incrementais:

| Versão | O que muda |
|---|---|
| V1 | XLM-RoBERTa ajustado sobre o texto bruto |
| V2 | V1 + pré-processamento leve (normalização de repetições, gírias e menções) |
| V3 | V2 + ajuste de limiar por classe (GHOST adaptado ao F1 macro) |
| V4 | V3 + regras contextuais (R1: alvo coletivo; R2: histórico da conversa) |

Um baseline TF-IDF + SVM linear é treinado nos mesmos folds como referência.

## Estrutura

```
tcc-toxicidade/
├── TCC_experimento.ipynb      notebook que executa o experimento na ordem (Google Colab)
├── requirements.txt
├── src/
│   ├── config.py              caminhos, hiperparâmetros e grades da V3 e da V4
│   ├── fontes.py              leitura das bases e conversão dos rótulos para 0/1/2
│   ├── unificacao.py          união das bases, duplicatas e criação dos 5 folds
│   ├── preprocessamento.py    texto da V1 (bruto) e da V2 (normalização leve)
│   ├── baseline_svm.py        TF-IDF + SVM linear
│   ├── treino_xlmr.py         fine-tuning do XLM-RoBERTa com focal loss ponderada
│   ├── limiar.py              V3: limiares por classe
│   ├── contexto.py            V4: regras R1 e R2
│   ├── avaliacao.py           métricas, testes estatísticos, tabelas e figuras
│   ├── explicabilidade.py     LIME na análise de erros
│   ├── prototipo.py           interface Gradio
│   ├── classificar.py         aplica um modelo treinado a qualquer arquivo de mensagens
│   └── pipeline.py            funções chamadas pelo notebook
├── lexicos/
│   └── grupos_protegidos.txt  léxico da regra R1
├── testes/                    testes de ponta a ponta com dados sintéticos
└── extras/                    contagem de termos e nuvens de palavras
```

## Bases de dados

As bases não são redistribuídas neste repositório. Cada uma deve ser obtida na fonte original,
respeitando a licença e os termos de uso de seus autores, e colocada em uma subpasta de
`Datasets/` (os nomes das subpastas são definidos em `pastas_bases`, no notebook).

| Base | Idioma | Domínio |
|---|---|---|
| OLID-BR (Trajano; Bordini; Vieira, 2023) | português | redes sociais |
| HateBR (Vargas et al., 2022) | português | redes sociais |
| ToLD-Br (Leite et al., 2020) | português | redes sociais |
| HLPHSD (Fortuna et al., 2019) | português | redes sociais |
| HEDOS (Lima et al., 2024) | português | redes sociais |
| GameTox (Naseem et al., 2025) | inglês | chat de jogo (World of Tanks) |
| CONDA (Weld et al., 2021) | inglês | chat de jogo (Dota 2) |
| ToxiGen (Hartvigsen et al., 2022) | inglês | sintética, usada só no treino |

Quando a pasta de uma base está vazia, `fontes.py` tenta baixá-la do Hugging Face Hub
(OLID-BR, HateBR, ToLD-Br, HLPHSD e ToxiGen). O ToxiGen exige aceitar os termos da base e
fazer login no Hugging Face com um token próprio; o token nunca deve ser gravado no código
nem enviado ao repositório.

## Execução

### Google Colab (forma usada no trabalho)

1. Copie este repositório para uma pasta do Google Drive, por exemplo
   `MyDrive/tcc-toxicidade`, e crie dentro dela a pasta `Datasets/` com as bases.
2. Abra `TCC_experimento.ipynb` no Colab, com GPU.
3. Ajuste a variável `TCC` da primeira célula para o caminho da pasta, se for diferente.
4. Execute as células em ordem. O treino das versões V1 e V2 (5 folds cada) salva cada fold
   ao terminar e é retomado do ponto em que parou se a sessão cair.

As saídas (base unificada, folds, probabilidades, tabelas, figuras e o modelo V2 do fold 0
usado pelo protótipo) ficam em `experimento/`.

### Teste rápido com dados sintéticos

Verifica se o código executa de ponta a ponta, sem GPU e sem as bases reais. Os números
gerados não têm relação com os resultados do trabalho.

```bash
pip install -r requirements.txt
python testes/criar_dados_sinteticos.py /tmp/teste
python testes/rodar_teste_sintetico.py /tmp/teste     # bases do trabalho (sintéticas)
python testes/teste_base_propria.py /tmp/teste       # base própria + classificar.py
python testes/teste_ofensa_odio.py /tmp/teste        # base só com ofensa e ódio
```

### Protótipo

Depois do experimento, a seção 7 do notebook abre uma interface Gradio que classifica uma
mensagem (com histórico opcional) e mostra a decisão da V2, da V3 e da V4.

## Usar com outra base

O sistema pode ser testado com qualquer base de mensagens rotuladas ou não, em CSV, TSV,
Parquet, JSON ou Excel. Há dois caminhos.

### 1. Treinar e avaliar as versões V1 a V4 com a sua base

A base é declarada em `bases_proprias`, na célula de configuração do notebook. Ela pode ser
usada sozinha ou junto das bases do trabalho:

```python
cfg = Config(
    base_dir=Path(TCC) / 'experimento_minha_base',
    dados_brutos_dir=Path(TCC) / 'Datasets',
    usar_bases=[],                 # [] = só a base própria; ou mantenha a lista original
    usar_toxigen=False,
    bases_proprias={
        'minha_base': {
            'arquivo': 'minha_base/mensagens.csv',   # relativo a dados_brutos_dir
            'col_texto': 'mensagem',
            'col_rotulo': 'classe',
            'mapa': {'normal': 0, 'insulto': 1, 'odio': 2},
            'idioma': 'pt',
            # 'col_conversa': 'id_partida', 'col_turno': 'ordem',   # opcionais
        },
    },
)
```

- `mapa` converte os rótulos originais para 0 (neutro), 1 (ofensivo) e 2 (discurso de ódio).
  Rótulos que não estão no mapa são descartados. Sem `mapa`, a coluna já deve conter 0, 1 ou 2.
- A base não precisa ter as três classes. Uma coleta de posts com apenas ofensa e ódio, por
  exemplo, usa `'mapa': {'ofensa': 1, 'odio': 2}`; os pesos de classe e o F1 macro passam a
  considerar só as classes presentes.
- `col_conversa` e `col_turno` são opcionais. Quando informados, mensagens da mesma conversa
  ficam no mesmo fold e a regra R2 da V4 passa a usar o histórico.
- O restante do notebook é executado sem alterações: unificação, folds, baseline, V1 e V2,
  V3, V4, testes estatísticos, tabelas e figuras, todos com o mesmo protocolo do trabalho.

### 2. Aplicar um modelo já treinado a um arquivo novo

Depois de um treino, `classificar.py` aplica o modelo V2 salvo (`modelo_v2_fold0`), os
limiares da V3 e as regras da V4 a qualquer arquivo. Se houver coluna de rótulo, mostra
F1 macro, precisão, *recall* e matriz de confusão de cada versão.

```bash
python src/classificar.py \
    --modelo experimento/modelo_v2_fold0 \
    --parametros experimento/resultados/parametros_por_fold.csv \
    --entrada minha_base.csv --col-texto mensagem \
    --col-rotulo classe --mapa '{"normal": 0, "insulto": 1, "odio": 2}' \
    --saida predicoes.csv
```

Sem `--col-rotulo`, o script apenas gera as predições. Sem `--parametros`, aplica só a V2.

### Outros idiomas

O XLM-RoBERTa é multilíngue, então o modelo aceita textos em outros idiomas. As partes
dependentes de idioma são o dicionário de gírias da V2 (`GIRIAS`, em
`src/preprocessamento.py`) e o léxico de grupos da regra R1 (`lexicos/grupos_protegidos.txt`,
em português e inglês). Para outro idioma, basta acrescentar os termos nesses dois arquivos
ou indicar outro léxico com `--lexico`.

## Licença

Código distribuído sob a licença MIT (arquivo `LICENSE`). As bases de dados seguem as
licenças de seus respectivos autores.
