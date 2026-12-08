import torch
import torch.nn.functional as F
from tokenizer import encode, decode

def gerar(modelo, inicio, n_caracteres, contexto, temperatura = 1.0):
    with torch.no_grad():
        dispositivo = next(modelo.parameters()).device
        trecho = torch.tensor([encode(inicio)], device=dispositivo)
        for i in range(n_caracteres):   
            entrada = trecho[:, -contexto:]
            logits = modelo(entrada)
            probs = F.softmax( logits[:,-1,:]/temperatura , dim=-1)
            proximo = torch.multinomial(probs, num_samples=1)
            trecho = torch.cat((trecho, proximo), dim = 1)
        return decode(trecho[0].tolist()) 