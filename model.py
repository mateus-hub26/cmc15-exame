import torch
import torch.nn as nn
import torch.nn.functional as F

#Modelo mais simples que serve como base, ele prevê um caractere olhando apenas para o último.
class Bigrama(nn.Module):
    def __init__(self, tamanho_vocab):
        super().__init__()
        self.tabela = nn.Embedding(tamanho_vocab, tamanho_vocab)

    def forward(self, x):
        return self.tabela(x)

#uma cabeça de atenção causal: cada posição faz uma média ponderada das anteriores, sem ver o futuro
class Cabeca(nn.Module):
    def __init__(self, dim, tamanho_cabeca, contexto, dropout=0.0):
        super().__init__()
        self.query = nn.Linear(dim, tamanho_cabeca, bias=False)
        self.key = nn.Linear(dim, tamanho_cabeca, bias=False)
        self.value = nn.Linear(dim, tamanho_cabeca, bias=False)
        self.register_buffer("mascara", torch.tril(torch.ones(contexto, contexto)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        pesos = q @ k.transpose(-2,-1)
        pesos = pesos/ k.shape[-1] ** 0.5
        T = k.shape[1]
        mascarado = pesos.masked_fill(self.mascara[:T, :T] == 0, float('-inf'))
        self.pesos = F.softmax(mascarado, dim = -1)  #guardado sem dropout, para visualização (atencao.py)
        return self.dropout(self.pesos) @ v  #dropout: zera aleatoriamente alguns pesos durante o treino

#Modelo com uma camada de atenção, sem MLP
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

#Cabeças funcionando em paralelo.
class MultiCabeca(nn.Module):
    def __init__(self,dim, n_cabecas, contexto, dropout=0.0):
        super().__init__()
        tamanho_cabecas = dim // n_cabecas
        self.camadas = nn.ModuleList([Cabeca(dim, tamanho_cabecas, contexto, dropout) for _ in range(n_cabecas)])
        self.projecao = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        cabecas = []
        for cabeca in self.camadas:
            nova = cabeca(x)
            cabecas.append(nova)
        return self.dropout(self.projecao( torch.cat(cabecas,dim=-1)))

# Processa cada posição isoladamente.
class MLP(nn.Module):
    def __init__(self,dim, dropout=0.0):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.ReLU(),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.rede(x)

#Atenção e MLP com conexões residuais: a saída de cada uma é somada ao x, sem substituí-lo.
class Bloco(nn.Module):
    def __init__(self, dim, n_cabecas, contexto, dropout=0.0):
        super().__init__()
        self.atencao = MultiCabeca(dim, n_cabecas, contexto, dropout)
        self.mlp = MLP(dim, dropout)
        self.norma1 = nn.LayerNorm(dim)
        self.norma2 = nn.LayerNorm(dim)
        
    def forward(self,x):
        x = x + self.atencao(self.norma1(x))
        x = x + self.mlp(self.norma2(x))
        return x

#Modelo completo: soma os embeddings de caractere e posição, passa por vários blocos e prevê o próximo caractere.
#dropout: fração de valores zerados durante o treino (0.0 = sem dropout), contra o sobreajuste.
class GPT(nn.Module):
    def __init__(self, dim, tamanho_vocab,  n_cabecas,contexto, n_camadas, dropout=0.0):
        super().__init__()
        self.letra = nn.Embedding(tamanho_vocab, dim)
        self.posicao = nn.Embedding(contexto, dim)
        self.blocos = nn.Sequential(*[Bloco(dim, n_cabecas, contexto, dropout) for _ in range(n_camadas)])
        self.normaf = nn.LayerNorm(dim)
        self.saida = nn.Linear(dim,tamanho_vocab)

    def forward(self, x):
        T = x.shape[1]
        soma = self.letra(x) + self.posicao(torch.arange(T,device = x.device))
        resultado = self.blocos(soma)
        resultadoN = self.normaf(resultado)
        return self.saida(resultadoN)
 