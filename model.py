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

class ModeloAtencao(nn.Module):
    def __init__(self,dim, tamanho_vocab, contexto, n_cabecas):
        super().__init__()
        self.letra = nn.Embedding(tamanho_vocab, dim)
        self.posicao = nn.Embedding(contexto, dim)
        self.atencao = MultiCabeca(dim, n_cabecas, contexto)
        self.saida = nn.Linear(dim, tamanho_vocab)

    def forward(self, x):
        T = x.shape[1]
        soma = self.letra(x) + self.posicao(torch.arange(T))
        resultado = self.atencao(soma)
        return self.saida(resultado)

class MultiCabeca(nn.Module):
    def __init__(self,dim, n_cabecas, contexto):
        super().__init__()
        tamanho_cabecas = dim // n_cabecas
        self.camadas = nn.ModuleList([Cabeca(dim, tamanho_cabecas, contexto) for _ in range(n_cabecas)])
        self.projecao = nn.Linear(dim, dim)

    def forward(self, x):
        cabecas = []
        for cabeca in self.camadas:
            nova = cabeca(x)
            cabecas.append(nova)
        return self.projecao( torch.cat(cabecas,dim=-1))

class MLP(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.ReLU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x):
        return self.rede(x)

class Bloco(nn.Module):
    def __init__(self, dim, n_cabecas, contexto):
        super().__init__()
        self.atencao = MultiCabeca(dim, n_cabecas, contexto)
        self.mlp = MLP(dim)
        self.norma1 = nn.LayerNorm(dim)
        self.norma2 = nn.LayerNorm(dim)
        
    def forward(self,x):
        x = x + self.atencao(self.norma1(x))
        x = x + self.mlp(self.norma2(x))
        return x
    
class GPT(nn.Module):
    def __init__(self, dim, tamanho_vocab,  n_cabecas,contexto, n_camadas):
        super().__init__()
        self.letra = nn.Embedding(tamanho_vocab, dim)
        self.posicao = nn.Embedding(contexto, dim)
        self.blocos = nn.Sequential(*[Bloco(dim, n_cabecas, contexto) for _ in range(n_camadas)])
        self.normaf = nn.LayerNorm(dim)
        self.saida = nn.Linear(dim,tamanho_vocab)

    def forward(self, x):
        T = x.shape[1]
        soma = self.letra(x) + self.posicao(torch.arange(T,device = x.device))
        resultado = self.blocos(soma)
        resultadoN = self.normaf(resultado)
        return self.saida(resultadoN)
 