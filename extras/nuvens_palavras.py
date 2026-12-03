"""Nuvens de palavras por idioma e classe (figura do Capítulo 4).
Uso: python extras/nuvens_palavras.py [freq_termos_por_classe.csv] [saida.pdf]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from wordcloud import WordCloud
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PASTA = Path(__file__).resolve().parent
ENTRADA = sys.argv[1] if len(sys.argv) > 1 else PASTA / 'freq_termos_por_classe.csv'
SAIDA = sys.argv[2] if len(sys.argv) > 2 else 'nuvens_palavras.pdf'
d = pd.read_csv(ENTRADA)
SW = set("""que não com pra uma mais mas por tem para isso meu ser como vai esse muito minha ele essa foi dia quem gente ter quando tudo nada sou dos você ela vou nem mesmo sem bem está fazer agora são ainda aqui ver hoje seu todo sua até das nos nas pelo pela ele eles elas isso aquilo era foram tá ta vc vcs né pois também tambem desse dessa nessa nesse aos num numa lá ali sim fala falar falando cara coisa vez porque pq the and for this that not are have can all what why him was get there with now its how your will one like got here they you but from more take off with dont too his her she has had been were who just out about our their them then than when which would could should into over also some any very only even still much many most such these those user mention https http url www com rt""".split())
MASK = {'fuck':'f**k','fucking':'f**king','fckng':'f**kng','shit':'sh*t','bitch':'b***h','retard':'r****d','faggot':'f****t','faggots':'f*****s','fag':'f*g','nigger':'n****r','kurwy':'k***y','ass':'a**','puta':'p**a','putinha':'p****ha','porra':'p***a','caralho':'c*****o','merda':'m***a','fdp':'f*p','viado':'v**do','pqp':'p*p','rape':'r**e','cunt':'c**t','dick':'d**k','whore':'wh**e','pau':'p*u','buceta':'b*****a','cu':'c*','macaco':'m****o','chimpanzees':'chimp*****s','mongols':'mong**s','vagabundo':'vag****do','vagabunda':'vag****da','retards':'r****ds','retarded':'r****ded','fufas':'f***s','homo':'h**o','foder':'f***r','fuder':'f***r','niggers':'n****rs','gays':'gays'}
ROOTS = re.compile(r'(fuck|fck|fuk|fking|shit|bitch|asshole|^ass$|pussy|bastard|retard|fag|nigg|kurw|jeba|cunt|dick|whore|puta|porra|caralh|merda|^fdp$|viad|^pqp$|bucet|^pica$|^fode|^fud|^foder|^cu$|macac|^rape$|chimp|mongol|fufa|homo$|^bunda$|kurv|^fkn$)')
def mascarar(w):
    if w in MASK: return MASK[w]
    if ROOTS.search(w) and len(w) > 2: return w[0] + '*'*(len(w)-2) + w[-1]
    return w
def score(lang, cls):
    g = d[(d.lang==lang)&(d.classe==cls)]; o = d[(d.lang==lang)&(d.classe!=cls)]
    n = g.n_classe.iloc[0]; no = o.groupby('classe').n_classe.first().sum()
    of = o.groupby('termo').n_docs.sum()
    s = {}
    for w, k in zip(g.termo, g.n_docs):
        if w in SW or len(w) < 3: continue
        p = k/n; q = (of.get(w, 0)+1)/(no+1)
        v = p*np.log(p/q)
        if v > 0: s[mascarar(w)] = v
    return dict(sorted(s.items(), key=lambda x:-x[1])[:80])
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
tit = {('pt',1):'(a) Ofensivo - português',('pt',2):'(b) Discurso de ódio - português',('en',1):'(c) Ofensivo - inglês',('en',2):'(d) Discurso de ódio - inglês'}
for a,(k,t) in zip(ax.flat, tit.items()):
    f = score(*k); print(k, list(f)[:25])
    wc = WordCloud(width=900, height=500, background_color='white', colormap='Greys', prefer_horizontal=0.95, random_state=42, min_font_size=8).generate_from_frequencies(f)
    a.imshow(wc.recolor(color_func=lambda *a_, **k_: 'rgb(30,30,30)' if np.random.rand()<.5 else 'rgb(90,90,90)', random_state=1), interpolation='bilinear'); a.set_title(t, fontsize=12); a.axis('off')
plt.tight_layout(); plt.savefig(SAIDA)
