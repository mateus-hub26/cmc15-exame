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
* PyTorch (testado com a versão 2.15) e matplotlib (só para o gráfico), listados em `requirements.txt`.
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

### Treinar

```
python train.py                     # preset pequeno (padrão)
python train.py --preset completo   # preset completo
python train.py --preset completo_dropout   # completo com dropout de 0,2
```

O script:

1. lê o corpus, converte os caracteres em números e separa 90% para treino e 10% para validação;
2. treina o GPT com a configuração do preset escolhido, avaliando a perda (entropia cruzada) em treino e validação a cada 500 passos;
3. salva o modelo treinado (pesos e configuração) em `resultados/gpt_<preset>.pt` e o histórico de perdas em `resultados/historico_<preset>.json`;
4. gera 300 caracteres a partir do início `"Capitu "` e imprime o texto no terminal.

Presets disponíveis (ambos com 5000 passos, taxa de aprendizado 10⁻³ e semente fixa, o que torna o resultado reprodutível):

| Preset | Blocos | Cabeças | Dimensão | Contexto | Lote | Parâmetros | Tempo (GPU RTX 3050) |
|---|---|---|---|---|---|---|---|
| `pequeno` | 4 | 4 | 128 | 64 | 32 | ~0,8 milhão | ~3 min |
| `completo` | 6 | 6 | 384 | 256 | 64 | ~10,8 milhões | ~55 min |
| `completo_dropout` | 6 | 6 | 384 | 256 | 64 | ~10,8 milhões | ~55 min |

O `completo_dropout` é igual ao `completo`, mas com *dropout* de 0,2 (durante o treino, 20% dos valores
em alguns pontos da rede são zerados aleatoriamente), para reduzir o sobreajuste. Os demais presets não usam dropout.

O script usa a GPU automaticamente se houver uma disponível (o dispositivo usado é impresso no início).
Em CPU o treino é bem mais lento: o preset pequeno leva da ordem de 10 minutos ou mais, e o completo
não é viável (estimativa de mais de 10 horas).

### Gerar texto com um modelo já treinado

```
python generate.py
python generate.py --preset completo --inicio "Capitu " --n 500 --temperatura 0.8 --top_k 10
```

Carrega `resultados/gpt_<preset>.pt` (é preciso ter treinado aquele preset antes) e imprime o texto
gerado, sem treinar de novo. A configuração do modelo é lida do próprio arquivo salvo. Funciona também sem GPU.

| Opção | Padrão | Significado |
|---|---|---|
| `--preset` | `pequeno` | qual modelo salvo carregar |
| `--inicio` | `"Capitu "` | texto inicial (só pode conter caracteres que aparecem no corpus) |
| `--n` | 500 | número de caracteres a gerar |
| `--temperatura` | 1.0 | valores menores que 1 deixam o texto mais conservador; maiores que 1, mais aleatório |
| `--top_k` | nenhum | sorteia o próximo caractere só entre os k mais prováveis |

### Gráfico das curvas de perda

```
python grafico.py
```

Desenha as curvas de treino e validação de todos os históricos em `resultados/` e salva a figura em
`relatorio/figuras/perdas.pdf`.

### Mapa de atenção

```
python atencao.py
python atencao.py --preset pequeno --frase "Capitu olhou para mim." --saida teste.pdf
```

Desenha os pesos de atenção de todas as cabeças do primeiro e do último bloco de um modelo salvo
(padrão: `completo`) para uma frase curta, e salva em `relatorio/figuras/atencao.pdf` (ou no arquivo
indicado em `--saida`). A frase deve ter no máximo o tamanho do contexto do modelo.

### Configurações

Os demais hiperparâmetros ficam no início de `train.py`:

| Variável | Significado |
|---|---|
| `TAXA_APRENDIZADO` | taxa de aprendizado do otimizador AdamW |
| `PASSOS` | número de passos de treino |
| `INTERVALO_PRINT` | a cada quantos passos a perda é avaliada |
| `LOTES_AVALIACAO` | quantos lotes são usados para estimar a perda |

Para criar um novo preset, basta acrescentar uma entrada ao dicionário `PRESETS` em `train.py`.
O `model.py` também contém os modelos mais simples usados para comparação, `Bigrama` e
`ModeloAtencao`; o salvamento e o `generate.py` funcionam apenas com o `GPT`.

## Resultados obtidos

Perda (entropia cruzada, em nats) ao final dos 5000 passos, com semente 0, numa GPU RTX 3050:

| Preset | Perda de treino | Perda de validação | Melhor validação |
|---|---|---|---|
| `pequeno` | 1,43 | 1,39 | 1,39 (passo 4999) |
| `completo` | 0,83 | 1,38 | 1,22 (passo 2500) |
| `completo_dropout` | 1,08 | 1,16 | 1,16 (passo 4999) |

Modelos mais simples, treinados por `python linhas_base.py` (contexto 8, dimensão 32, 2000 passos,
semente 0, na CPU; log em `resultados/log_linhas_base.txt`):

| Modelo | Parâmetros | Perda de treino | Perda de validação |
|---|---|---|---|
| Bigrama | 13.924 | 2,39 | 2,36 |
| Atenção, 1 cabeça | 12.054 | 2,35 | 2,32 |
| Atenção, 4 cabeças | 12.054 | 2,22 | 2,18 |
| GPT, 4 blocos, 4 cabeças | 58.422 | 2,23 | 2,21 |

Para comparação, um modelo que sorteia os 118 caracteres com a mesma probabilidade tem perda
ln 118 ≈ 4,77. As curvas completas estão em `resultados/historico_<preset>.json` e na figura gerada
pelo `grafico.py`; a análise está no relatório.

## Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `data/machado.txt` | corpus de treino |
| `tokenizer.py` | vocabulário de caracteres e funções `encode` / `decode` |
| `data.py` | divisão treino/validação e sorteio de lotes (`get_batch`) |
| `model.py` | modelos: bigrama, atenção causal (uma e várias cabeças), MLP, bloco do Transformer e GPT |
| `train.py` | presets, loop de treino, avaliação, salvamento do modelo e do histórico |
| `generate.py` | função `gerar` (geração autorregressiva com temperatura e top-k) e carregamento de um modelo salvo |
| `grafico.py` | curvas de perda a partir dos históricos salvos |
| `atencao.py` | mapa dos pesos de atenção de um modelo salvo |
| `linhas_base.py` | treina os modelos de comparação (bigrama, atenção, GPT minúsculo) com semente fixa |
| `resultados/` | modelos treinados (`.pt`, fora do Git), históricos de perda (`.json`) e logs de treino |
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
