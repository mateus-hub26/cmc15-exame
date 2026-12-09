from tokenizer import tokens
import torch

dados = torch.tensor(tokens)
corte = int(0.9 * len(dados))

treino = dados[:corte]
validacao = dados[corte:]
#essa função gera lotes aleatórios, esses conjuntos de exemplos são processados juntos, a ideia é que o y seja igual ao x só que deslocado um índice
def get_batch(divisao, batch_size, contexto):
    x = []
    y = []

    posicoes = torch.randint(len(divisao) - contexto,(batch_size,))
    for p in posicoes:
        x.append(divisao[p : p + contexto])
        y.append(divisao[p + 1 : p + contexto + 1]) 
    return torch.stack(x), torch.stack(y)

