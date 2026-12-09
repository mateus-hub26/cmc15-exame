"""Desenha os pesos de atenção de um modelo salvo para uma frase (mapa de atenção).

Uso:
    python atencao.py                                   # preset completo, frase padrão
    python atencao.py --preset pequeno --frase "Capitu olhou para mim."
    python atencao.py --frase "uma frase maior" --saida teste.pdf    # sem sobrescrever a figura do relatório

Cada quadro mostra uma cabeça: a linha i indica para quais caracteres anteriores (colunas)
a posição i distribuiu sua atenção. Mostra todas as cabeças do primeiro e do último bloco.
A figura é salva em relatorio/figuras/atencao.pdf, na largura das duas colunas do artigo.
"""
import argparse
import os

import matplotlib.pyplot as plt
import torch

from model import GPT
from tokenizer import encode

parser = argparse.ArgumentParser(description="Mapa de atenção de um modelo salvo.")
parser.add_argument("--preset", default="completo", help="carrega resultados/gpt_<preset>.pt")
parser.add_argument("--frase", default="Capitu olhou para mim.", help="frase analisada (curta)")
parser.add_argument("--saida", default="relatorio/figuras/atencao.pdf", help="arquivo da figura")
args = parser.parse_args()

salvo = torch.load(f"resultados/gpt_{args.preset}.pt", map_location="cpu")
modelo = GPT(**salvo["config"])
modelo.load_state_dict(salvo["pesos"])
modelo.eval()  # desliga o dropout, se houver

# Um forward só para preencher o atributo .pesos de cada Cabeca
x = torch.tensor([encode(args.frase)])
with torch.no_grad():
    modelo(x)

blocos = [0, len(modelo.blocos) - 1]  # primeiro e último bloco
n_cabecas = len(modelo.blocos[0].atencao.camadas)
rotulos = [c if c != " " else "␣" for c in args.frase]  # espaço visível

plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, eixos = plt.subplots(len(blocos), n_cabecas, figsize=(7.16, 1.45 * len(blocos)), squeeze=False)

for linha, b in enumerate(blocos):
    for h in range(n_cabecas):
        pesos = modelo.blocos[b].atencao.camadas[h].pesos[0]  # (T, T) do único exemplo do lote
        ax = eixos[linha][h]
        ax.imshow(pesos.numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"bloco {b + 1}, cabeça {h + 1}", fontsize=7)
        # rótulos (caracteres) só na borda da figura, para não sobrepor
        ax.set_xticks(range(len(rotulos)) if linha == len(blocos) - 1 else [])
        ax.set_yticks(range(len(rotulos)) if h == 0 else [])
        if linha == len(blocos) - 1:
            ax.set_xticklabels(rotulos, fontsize=3.5)
        if h == 0:
            ax.set_yticklabels(rotulos, fontsize=3.5)
        ax.tick_params(length=0, pad=1)

saida = args.saida
os.makedirs(os.path.dirname(saida) or ".", exist_ok=True)
plt.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
plt.savefig(saida, bbox_inches="tight")
print("figura salva em", saida)
