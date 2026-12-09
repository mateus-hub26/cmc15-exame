"""Desenha as curvas de perda (treino e validação) salvas pelo train.py.

Uso:
    python grafico.py                                  # todos os resultados/historico_*.json
    python grafico.py arquivo1.json arquivo2.json      # só os arquivos indicados

A figura é salva em relatorio/figuras/perdas.pdf, no tamanho de uma coluna do artigo.
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt

# ordem: "pequeno" primeiro, depois "completo" e "completo_dropout"
arquivos = sys.argv[1:] or sorted(glob.glob("resultados/historico_*.json"), key=lambda a: ("pequeno" not in a, a))
if not arquivos:
    sys.exit("nenhum histórico encontrado: rode o train.py antes")
saida = "relatorio/figuras/perdas.pdf"

# Tamanho de uma coluna do template IEEE (~3,5 polegadas) e fontes pequenas
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
plt.figure(figsize=(3.5, 2.4))

for i, arquivo in enumerate(arquivos):
    with open(arquivo, encoding="utf-8") as f:
        historico = json.load(f)
    config = historico["config"]
    nome = f"$d={config['dim']}$, $N={config['n_camadas']}$, $T={config['contexto']}$"
    if config.get("dropout", 0) > 0:
        nome += f", dropout {config['dropout']}".replace(".", ",")
    cor = f"C{i}"  # mesma cor para treino e validação do mesmo modelo
    plt.plot(historico["passos"], historico["treino"], "--", color=cor, label=f"treino ({nome})")
    plt.plot(historico["passos"], historico["validacao"], "-", color=cor, label=f"validação ({nome})")

plt.xlabel("passo de treinamento")
plt.ylabel("perda (entropia cruzada)")
plt.grid(True, alpha=0.3)
plt.legend(fontsize=6)

os.makedirs(os.path.dirname(saida), exist_ok=True)
plt.savefig(saida, bbox_inches="tight")
print("figura salva em", saida)
