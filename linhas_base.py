#Roda de novo, com semente fixa, os experimentos iniciais da Tabela II do relatório:
#bigrama, atenção com 1 e 4 cabeças e GPT minúsculo (contexto 8, dimensão 32), na CPU.
from data import get_batch, treino, validacao
from model import Bigrama, ModeloAtencao, GPT
from tokenizer import vocab
from generate import gerar
import torch
import torch.nn.functional as F
import json
import time

TAMANHO_LOTE = 32
CONTEXTO = 8
DIM = 32
PASSOS = 2000
INTERVALO_PRINT = 200
LOTES_AVALIACAO = 50
V = len(vocab)

#nome: (função que cria o modelo, taxa de aprendizado), com os valores usados na primeira vez
EXPERIMENTOS = {
    "bigrama":         (lambda: Bigrama(V), 1e-2),
    "atencao_1":       (lambda: ModeloAtencao(DIM, V, CONTEXTO, 1), 1e-2),
    "atencao_4":       (lambda: ModeloAtencao(DIM, V, CONTEXTO, 4), 1e-2),
    "gpt_minusculo":   (lambda: GPT(DIM, V, 4, CONTEXTO, 4), 3e-4),
}

def avaliar(modelo, divisao):
    modelo.eval()
    soma = 0
    with torch.no_grad():
        for _ in range(LOTES_AVALIACAO):
            x, y = get_batch(divisao, TAMANHO_LOTE, CONTEXTO)
            soma += F.cross_entropy(modelo(x).view(-1, V), y.view(-1)).item()
    modelo.train()
    return soma / LOTES_AVALIACAO

torch.set_num_threads(4)
resumo = {}
for nome, (criar, taxa) in EXPERIMENTOS.items():
    torch.manual_seed(0)
    modelo = criar()
    otimizador = torch.optim.AdamW(modelo.parameters(), taxa)
    n_param = sum(p.numel() for p in modelo.parameters())
    print(f"=== {nome}: {n_param} parâmetros, taxa {taxa}")
    inicio = time.time()
    for passo in range(PASSOS):
        x, y = get_batch(treino, TAMANHO_LOTE, CONTEXTO)
        perda = F.cross_entropy(modelo(x).view(-1, V), y.view(-1))
        otimizador.zero_grad()
        perda.backward()
        otimizador.step()
        if passo % INTERVALO_PRINT == 0 or passo == PASSOS - 1:
            pt, pv = avaliar(modelo, treino), avaliar(modelo, validacao)
            print(passo, pt, pv)
    duracao = time.time() - inicio
    resumo[nome] = {"parametros": n_param, "taxa": taxa, "treino": pt, "validacao": pv, "segundos": round(duracao, 1)}
    print(gerar(modelo, "Capitu ", 200, CONTEXTO))
    print()

with open("resultados/linhas_base.json", "w", encoding="utf-8") as f:
    json.dump(resumo, f, indent=2)
print(json.dumps(resumo, indent=2))
