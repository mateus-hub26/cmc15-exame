import torch
import torch.nn.functional as F
from tokenizer import encode, decode

#função cuja finalidade é gerar o output um caractere por vez a partir de texto inicial.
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

if __name__ == "__main__":
    from model import GPT
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    salvo = torch.load("resultados/gpt.pt", map_location=dispositivo)
    modelo = GPT(**salvo["config"])
    modelo.load_state_dict(salvo["pesos"])
    modelo.to(dispositivo)
    print(gerar(modelo, "Capitu ", 500, salvo["config"]["contexto"]))

