# Modelo de linguagem pequeno GPT-like baseado em Transformer, do zero

**Projeto do Exame de CMC-15**

**Autores:** Gabriel Negreiro, Marcello Ryaj, Mateus Levi

Neste projeto, desenvolvemos um modelo de linguagem pequeno com a mesma
arquitetura do GPT, treinado por aprendizado auto-supervisionado.
A tarefa do modelo é prever o próximo caractere de um
texto: o próprio texto fornece as respostas, sem necessidade de rótulos.
Depois de treinado, o modelo gera texto novo no estilo do corpus de treino,
formado pelas obras de Machado de Assis em domínio público.

O modelo foi implementado do zero. Do PyTorch, usamos apenas o básico:
tensores, cálculo automático de gradientes e o otimizador. A atenção, a
camadas do Transformer e o loop de treinamento foram escritos pelo grupo,
sem módulos prontos como `nn.Transformer`. O objetivo é entender, na
prática, como um modelo de linguagem é construído e treinado.

## Uso de IA generativa

Até agora, o uso do Claude Opus 5.5 pelo Claude Code foi para melhor entendimento do escopo do projeto e estudo da área, escreveu a introdução do README e recomendação de estrutura de arquivos de repositório, que foi ajustada pelos membros do grupo.
