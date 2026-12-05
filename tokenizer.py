with open("data/machado.txt", encoding="utf-8") as f:
    texto = f.read()
vocab = sorted(set(texto))

numero = {}
caractere = {}
for i, c in enumerate(vocab):
    numero[c] = i
    caractere[i] = c

def encode(s):
    numeros = []
    for c in s:
        numeros.append(numero[c])
    return numeros

def decode(numeros):
    caracteres = []
    for i in numeros:
        caracteres.append(caractere[i])
    return "".join(caracteres)

tokens = encode(texto)