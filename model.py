import torch
import torch.nn as nn
import torch.nn.functional as F

class Bigrama(nn.Module):
    def __init__(self, tamanho_vocab):
        super().__init__()
        self.tabela = nn.Embedding(tamanho_vocab, tamanho_vocab)

    def forward(self, x):
        return self.tabela(x)

class Cabeca(nn.Module):
    def __init__(self, dim, tamanho_cabeca, contexto):
        super().__init__()
        self.query = nn.Linear(dim, tamanho_cabeca, bias=False)
        self.key = nn.Linear(dim, tamanho_cabeca, bias=False)
        self.value = nn.Linear(dim, tamanho_cabeca, bias=False)
        self.register_buffer("mascara", torch.tril(torch.ones(contexto, contexto)))

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        pesos = q @ k.transpose(-2,-1)
        pesos = pesos/ k.shape[-1] ** 0.5
        T = k.shape[1]
        mascarado = pesos.masked_fill(self.mascara[:T, :T] == 0, float('-inf'))
        self.pesos = F.softmax(mascarado, dim = -1)
        return self.pesos @ v


if __name__ == "__main__":
    modelo = Bigrama(118)
    x = torch.randint(118,(4, 8))
    print(modelo(x).shape)

if __name__ == "__main__":
    cabeca = Cabeca(dim=8, tamanho_cabeca=8, contexto=4)
    x = torch.randn(1, 4, 8)
    saida = cabeca(x)

    print(saida.shape)  
    print(cabeca.pesos)    