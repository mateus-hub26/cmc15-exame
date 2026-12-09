from data import get_batch, treino, validacao
from model import Bigrama, ModeloAtencao, GPT
from tokenizer import vocab
from generate import gerar
import torch
import torch.nn.functional as F
import os

os.makedirs("resultados", exist_ok=True)
   
#hiperparâmetros
TAMANHO_LOTE = 32
CONTEXTO = 64
TAMANHO_VOCAB = len(vocab)
TAXA_APRENDIZADO = 1e-3
PASSOS = 5000
INTERVALO_PRINT = 500
LOTES_AVALIACAO = 50
DIM = 128
N_CABECAS = 4
N_CAMADAS = 4
config =  { "dim" : DIM, "tamanho_vocab" : TAMANHO_VOCAB, "n_cabecas" : N_CABECAS, "contexto" : CONTEXTO, "n_camadas" : N_CAMADAS}

torch.manual_seed(0)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print(dispositivo)

modelo = GPT(**config).to(dispositivo)
#modelo = Bigrama(TAMANHO_VOCAB)
otimizador = torch.optim.AdamW(modelo.parameters(), TAXA_APRENDIZADO)

#Função responsável por fazer a estimativa de perda média em lotes sorteados.
def avaliar(divisao):
    soma_perdas = 0
    with torch.no_grad():
        for i in range(LOTES_AVALIACAO):
            x, y = get_batch(divisao, TAMANHO_LOTE, CONTEXTO)
            x, y = x.to(dispositivo), y.to(dispositivo)
            logits = modelo(x).view(-1, TAMANHO_VOCAB)
            y = y.view(-1)
            perda = F.cross_entropy(logits, y)
            soma_perdas = soma_perdas + perda
        perda_media = soma_perdas / LOTES_AVALIACAO
        return perda_media.item()

#Loop responsável por fazer o treinamento do modelo
for passo in range(PASSOS):
    x, y = get_batch(treino, TAMANHO_LOTE, CONTEXTO)
    x, y = x.to(dispositivo), y.to(dispositivo)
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
objeto ={"config" : config, "pesos" : modelo.state_dict()}
caminho = "resultados/gpt.pt"
torch.save(objeto, caminho)

print(gerar(modelo, "Capitu ", 300, CONTEXTO))
