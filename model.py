import torch
import torch.nn as nn

class Bigrama(nn.Module):
    def __init__(self, tamanho_vocab):
        super().__init__()
        self.tabela = nn.Embedding(tamanho_vocab, tamanho_vocab)

    def forward(self,x):
        return self.tabela(x)

if __name__ == "__main__":
    modelo = Bigrama(118)
    x = torch.randint(118,(4, 8))
    print(modelo(x).shape)