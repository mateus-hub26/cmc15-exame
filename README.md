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
tensores, cálculo automático de gradientes e o otimizador. A atenção, as
camadas do Transformer e o loop de treinamento foram escritos pelo grupo,
sem módulos prontos como `nn.Transformer`. O objetivo é entender, na
prática, como um modelo de linguagem é construído e treinado.

## Dados

Os dados do projeto estão concatenados no arquivo data/machado.txt, eles foram obtidos no site [Project Gutenberg](https://www.gutenberg.org/), o arquivo conta com quase 3 milhões de caracteres, as obras usadas foram *Poesias Completas*, *Dom Casmurro*, *Memórias Póstumas de Brás Cubas*, *Quincas Borba*, *Esaú e Jacó*, *Memorial de Aires*, *A Mão e a Luva*, *Helena*, *Iaiá Garcia*.

Alguns detalhes do corpus:

* A grafia é antiga, as edições são as originais, então aparecem termos como "elle", "Yayá", "sympathico".
* A edição usada não tinha o último capítulo do livro *Esaú e Jacó*, preferimos não adicionar para não correr o risco de misturar edições e além disso, essa ausência tem baixo impacto no corpus.
* Removidos cabeçalhos e rodapés de licença, restos de HTML, marcadores de notas e títulos das obras; corrigidos erros de digitalização; travessões e linhas em branco padronizados.

## Uso de IA generativa

Uso do Claude Opus 5.5 pelo Claude Code:

* Melhor entendimento do escopo do projeto e estudo da área.
* Escreveu a introdução do README e recomendação de estrutura de arquivos de repositório, que foi ajustada pelos membros do grupo.
* Verificação da qualidade do arquivo machado.txt(obras sugeridas por IA) que serve como corpus do modelo, após apontar alguns problemas, a maioria foi corrigida a mão, no entanto foi pedido para a IA padronizar as linhas em branco entre capítulos e obras.
* Foi usada para fornecer materiais de estudo (artifacts) com teoria e exemplos de várias etapas do projeto.
* Apoio na sintaxe do código .
* escreveu o resumo e a introdução que depois foram revisadas pelo grupo.
