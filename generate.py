import torch
import torch.nn.functional as F
from tokenizer import encode, decode

#função cuja finalidade é gerar o output um caractere por vez a partir de texto inicial.
#top_k (opcional): sorteia só entre os k caracteres mais prováveis.
def gerar(modelo, inicio, n_caracteres, contexto, temperatura = 1.0, top_k = None):
    modelo.eval()  #desliga o dropout durante a geração
    with torch.no_grad():
        dispositivo = next(modelo.parameters()).device
        trecho = torch.tensor([encode(inicio)], device=dispositivo)
        for i in range(n_caracteres):
            entrada = trecho[:, -contexto:]
            logits = modelo(entrada)
            ultimos = logits[:,-1,:]/temperatura
            if top_k is not None:
                #zera a chance (logit -inf) de todos fora dos k maiores
                k_maiores, _ = torch.topk(ultimos, top_k)
                ultimos[ultimos < k_maiores[:, [-1]]] = float('-inf')
            probs = F.softmax(ultimos, dim=-1)
            proximo = torch.multinomial(probs, num_samples=1)
            trecho = torch.cat((trecho, proximo), dim = 1)
        return decode(trecho[0].tolist())

#Uso: python generate.py --preset completo --inicio "Capitu " --n 500 --temperatura 0.8 --top_k 10
if __name__ == "__main__":
    import argparse
    from model import GPT
    parser = argparse.ArgumentParser(description="Gera texto com um modelo salvo pelo train.py.")
    parser.add_argument("--preset", default="pequeno", help="carrega resultados/gpt_<preset>.pt (padrão: pequeno)")
    parser.add_argument("--inicio", default="Capitu ", help="texto inicial")
    parser.add_argument("--n", type=int, default=500, help="número de caracteres a gerar")
    parser.add_argument("--temperatura", type=float, default=1.0, help="<1 mais conservador, >1 mais aleatório")
    parser.add_argument("--top_k", type=int, default=None, help="sortear só entre os k mais prováveis")
    args = parser.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    salvo = torch.load(f"resultados/gpt_{args.preset}.pt", map_location=dispositivo)
    modelo = GPT(**salvo["config"])
    modelo.load_state_dict(salvo["pesos"])
    modelo.to(dispositivo)
    print(gerar(modelo, args.inicio, args.n, salvo["config"]["contexto"], args.temperatura, args.top_k))
