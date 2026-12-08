from data import get_batch, treino, validacao
from model import Bigrama, ModeloAtencao, GPT
from tokenizer import vocab
from generate import gerar
import torch
import torch.nn.functional as F


#hiperparâmetros
TAMANHO_LOTE = 32
CONTEXTO = 8
TAMANHO_VOCAB = len(vocab)
TAXA_APRENDIZADO = 3e-4
PASSOS = 2000
INTERVALO_PRINT = 200
LOTES_AVALIACAO = 50
DIM = 32
N_CABECAS = 4
N_CAMADAS = 4

torch.manual_seed(0)

modelo = GPT(DIM,TAMANHO_VOCAB,N_CABECAS, CONTEXTO, N_CAMADAS)
#modelo = Bigrama(TAMANHO_VOCAB)
otimizador = torch.optim.AdamW(modelo.parameters(), TAXA_APRENDIZADO)

def avaliar(divisao):
    soma_perdas = 0
    with torch.no_grad():
        for i in range(LOTES_AVALIACAO):
            x, y = get_batch(divisao, TAMANHO_LOTE, CONTEXTO)
            logits = modelo(x).view(-1, TAMANHO_VOCAB)
            y = y.view(-1)
            perda = F.cross_entropy(logits, y)
            soma_perdas = soma_perdas + perda
        perda_media = soma_perdas / LOTES_AVALIACAO
        return perda_media.item()


for passo in range(PASSOS):
    x, y = get_batch(treino, TAMANHO_LOTE, CONTEXTO)
    logits = modelo(x).view(-1, TAMANHO_VOCAB)
    y = y.view(-1)
    perda = F.cross_entropy(logits,y)
    otimizador.zero_grad()
    perda.backward()
    otimizador.step()
    if passo % INTERVALO_PRINT == 0 or passo == PASSOS -1:
        perda_treino = avaliar(treino)
        perda_validacao = avaliar(validacao)
        print(passo, perda_treino, perda_validacao)

print(gerar(modelo, "Capitu ", 300, CONTEXTO))
