with open("data/machado.txt", encoding="utf-8") as f:
    texto = f.read()
vocab = sorted(set(texto)) #caracteres distintos do corpus, a tokenização é feita por caractere.

numero = {}
caractere = {}
for i, c in enumerate(vocab):
    numero[c] = i
    caractere[i] = c

#faz a conversão de caracteres em números
def encode(s):
    numeros = []
    for c in s:
        numeros.append(numero[c])
    return numeros

#faz a conversão de números em caracteres
def decode(numeros):
    caracteres = []
    for i in numeros:
        caracteres.append(caractere[i])
    return "".join(caracteres)

tokens = encode(texto)