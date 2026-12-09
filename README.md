# Modelo de linguagem pequeno GPT-like baseado em Transformer, do zero

**Projeto do Exame de CMC-15**

**Autores:** Gabriel Negreiro Oliveira, Marcello Ryaj de Almeida Santos, Mateus Levi Morais Feitosa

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

Este arquivo é o manual do usuário do projeto. O relatório está em
`relatorio/LLM_do_zero.pdf`.

## Requisitos

* Python 3 (testado com Python 3.15).
* PyTorch (testado com a versão 2.15), única dependência, listada em `requirements.txt`.
* GPU NVIDIA é opcional: o código roda em CPU.

## Instalação

1. Baixe o repositório (ou descompacte o `.zip` da entrega) e entre na pasta do projeto:

   ```
   git clone https://github.com/mateus-hub26/cmc15-exame.git
   cd cmc15-exame
   ```

2. (Opcional) Crie e ative um ambiente virtual:

   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # Linux/macOS
   ```

3. Instale as dependências:

   ```
   pip install -r requirements.txt
   ```

   Esse comando instala o PyTorch para CPU. Para treinar na GPU NVIDIA, instale o
   PyTorch com CUDA usando o comando gerado em
   [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

O corpus (`data/machado.txt`) já vem no repositório; não é preciso baixar nada além disso.

## Como rodar

Todos os comandos devem ser executados **a partir da pasta raiz do projeto**,
pois o corpus é lido pelo caminho relativo `data/machado.txt`.

### Treinar e gerar texto

```
python train.py
```

O script:

1. lê o corpus, converte os caracteres em números e separa 90% para treino e 10% para validação;
2. treina o modelo escolhido no próprio `train.py`, avaliando a perda (entropia cruzada) em treino e validação a cada `INTERVALO_PRINT` passos;
3. salva o modelo treinado (pesos e configuração) em `resultados/gpt.pt`;
4. gera 300 caracteres a partir do início `"Capitu "` e imprime o texto no terminal.

O script usa a GPU automaticamente se houver uma disponível (o dispositivo usado é impresso no início).
Com as configurações atuais (5000 passos), o treino leva cerca de 3 minutos numa GPU RTX 3050;
em CPU, leva bem mais (da ordem de 10 minutos ou mais, dependendo do processador).

### Gerar texto com um modelo já treinado

```
python generate.py
```

Carrega `resultados/gpt.pt` (é preciso ter rodado `train.py` antes) e imprime 500 caracteres
gerados a partir de `"Capitu "`, sem treinar de novo. A configuração do modelo é lida do
próprio arquivo salvo. Funciona também sem GPU.

### Configurações

Os hiperparâmetros ficam no início de `train.py`:

| Variável | Significado |
|---|---|
| `TAMANHO_LOTE` | número de trechos por lote de treino |
| `CONTEXTO` | quantos caracteres o modelo enxerga para prever o próximo |
| `DIM` | dimensão dos embeddings |
| `N_CABECAS` | número de cabeças de atenção por bloco |
| `N_CAMADAS` | número de blocos do Transformer |
| `TAXA_APRENDIZADO` | taxa de aprendizado do otimizador AdamW |
| `PASSOS` | número de passos de treino |
| `INTERVALO_PRINT` | a cada quantos passos a perda é avaliada |
| `LOTES_AVALIACAO` | quantos lotes são usados para estimar a perda |

Os hiperparâmetros do modelo são reunidos no dicionário `config`, usado tanto para criar o
`GPT` quanto para salvá-lo. O `model.py` também contém os modelos mais simples usados para
comparação, `Bigrama(TAMANHO_VOCAB)` e `ModeloAtencao(DIM, TAMANHO_VOCAB, CONTEXTO, N_CABECAS)`;
o salvamento e o `generate.py` funcionam apenas com o `GPT`.

Na chamada `gerar(modelo, inicio, n_caracteres, contexto, temperatura)`, no final de
`train.py`, é possível mudar o texto inicial, o número de caracteres gerados e a
temperatura (valores menores que 1 deixam o texto mais conservador; maiores que 1,
mais aleatório). O texto inicial só pode conter caracteres que aparecem no corpus.

## Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `data/machado.txt` | corpus de treino |
| `tokenizer.py` | vocabulário de caracteres e funções `encode` / `decode` |
| `data.py` | divisão treino/validação e sorteio de lotes (`get_batch`) |
| `model.py` | modelos: bigrama, atenção causal (uma e várias cabeças), MLP, bloco do Transformer e GPT |
| `train.py` | hiperparâmetros, loop de treino, avaliação e geração |
| `generate.py` | função `gerar`, geração autoregressiva de texto |
| `requirements.txt` | dependências |
| `relatorio/` | relatório em LaTeX (template IEEE) e PDF |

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
