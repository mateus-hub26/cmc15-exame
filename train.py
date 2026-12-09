from data import get_batch, treino, validacao
from model import Bigrama, ModeloAtencao, GPT
from tokenizer import vocab
from generate import gerar
import torch
import torch.nn.functional as F
import os
import json
import argparse

#Presets: conjuntos de hiperparâmetros que mudam entre o modelo pequeno e o completo
PRESETS = {
    "pequeno":          {"lote": 32, "contexto": 64,  "dim": 128, "n_cabecas": 4, "n_camadas": 4, "dropout": 0.0},  #~0,8 M parâmetros, ~3 min na GPU
    "completo":         {"lote": 64, "contexto": 256, "dim": 384, "n_cabecas": 6, "n_camadas": 6, "dropout": 0.0},  #~10,8 M parâmetros, ~55 min na GPU
    "completo_dropout": {"lote": 64, "contexto": 256, "dim": 384, "n_cabecas": 6, "n_camadas": 6, "dropout": 0.2},  #igual ao completo, com dropout
}

#Escolha do preset pela linha de comando: python train.py --preset completo
parser = argparse.ArgumentParser(description="Treina o GPT de caracteres no corpus do Machado de Assis.")
parser.add_argument("--preset", choices=PRESETS.keys(), default="pequeno", help="configuração do modelo (padrão: pequeno)")
args = parser.parse_args()
preset = PRESETS[args.preset]
print("preset:", args.preset)

os.makedirs("resultados", exist_ok=True)

#hiperparâmetros
TAMANHO_LOTE = preset["lote"]
CONTEXTO = preset["contexto"]
TAMANHO_VOCAB = len(vocab)
TAXA_APRENDIZADO = 1e-3
PASSOS = 5000
INTERVALO_PRINT = 500
LOTES_AVALIACAO = 50
DIM = preset["dim"]
N_CABECAS = preset["n_cabecas"]
N_CAMADAS = preset["n_camadas"]
config =  { "dim" : DIM, "tamanho_vocab" : TAMANHO_VOCAB, "n_cabecas" : N_CABECAS, "contexto" : CONTEXTO, "n_camadas" : N_CAMADAS, "dropout" : preset["dropout"]}

torch.manual_seed(0)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print(dispositivo)

modelo = GPT(**config).to(dispositivo)
#modelo = Bigrama(TAMANHO_VOCAB)
otimizador = torch.optim.AdamW(modelo.parameters(), TAXA_APRENDIZADO)

#Função responsável por fazer a estimativa de perda média em lotes sorteados.
def avaliar(divisao):
    modelo.eval()  #desliga o dropout durante a avaliação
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
        modelo.train()  #volta ao modo de treino (dropout ligado)
        return perda_media.item()

#Histórico das avaliações, salvo em JSON para gerar os gráficos (grafico.py)
passos_avaliados = []
perdas_treino = []
perdas_validacao = []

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
        passos_avaliados.append(passo)
        perdas_treino.append(perda_treino)
        perdas_validacao.append(perda_validacao)

objeto ={"config" : config, "pesos" : modelo.state_dict()}
caminho = f"resultados/gpt_{args.preset}.pt"  #um arquivo por preset, para um não sobrescrever o outro
torch.save(objeto, caminho)

#Salva o histórico de perdas junto com a configuração do modelo que o gerou
historico = {"config": config, "passos": passos_avaliados,
             "treino": perdas_treino, "validacao": perdas_validacao}
with open(f"resultados/historico_{args.preset}.json", "w", encoding="utf-8") as f:
    json.dump(historico, f, indent=2)

print(gerar(modelo, "Capitu ", 300, CONTEXTO))
