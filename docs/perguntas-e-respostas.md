# Perguntas e respostas: funcionamento interno de uma LLM

> **Nota:** perguntas e respostas reconstruídas a partir do resumo principal do `README.md`, organizadas em ordem lógica de leitura. Não são a transcrição literal da conversa original. Assuntos de cache (prompt caching, preço de KV cache, cache local) ficaram de fora de propósito.

## Sumário

1. [O que uma LLM faz, no fundo?](#1-o-que-uma-llm-faz-no-fundo)
2. [O que é um token?](#2-o-que-é-um-token)
3. [O que é o embedding e de onde vêm esses números?](#3-o-que-é-o-embedding-e-de-onde-vêm-esses-números)
4. [Como o modelo sabe a ordem das palavras?](#4-como-o-modelo-sabe-a-ordem-das-palavras)
5. [O que acontece quando o vetor passa pelas camadas?](#5-o-que-acontece-quando-o-vetor-passa-pelas-camadas)
6. [O que é o x em cada camada?](#6-o-que-é-o-x-em-cada-camada)
7. [O que são Q, K e V?](#7-o-que-são-q-k-e-v)
8. [De onde vêm as matrizes W_Q, W_K e W_V? Elas são neurônios?](#8-de-onde-vêm-as-matrizes-w_q-w_k-e-w_v-elas-são-neurônios)
9. [Como a atenção calcula o novo vetor do token?](#9-como-a-atenção-calcula-o-novo-vetor-do-token)
10. [Por que um token só olha para os anteriores?](#10-por-que-um-token-só-olha-para-os-anteriores)
11. [O que faz a rede feed-forward?](#11-o-que-faz-a-rede-feed-forward)
12. [O que é a conexão residual e por que ela importa?](#12-o-que-é-a-conexão-residual-e-por-que-ela-importa)
13. [Como o vetor final vira o próximo token?](#13-como-o-vetor-final-vira-o-próximo-token)
14. [Como os pesos são treinados?](#14-como-os-pesos-são-treinados)
15. [Como fica o caminho completo de um token?](#15-como-fica-o-caminho-completo-de-um-token)

---

## Fundamentos

### 1. O que uma LLM faz, no fundo?

Recebe uma sequência de tokens e prevê qual deve ser o **próximo token**. Para gerar um texto, ela repete isso: escolhe um token, coloca ele no fim da sequência e prevê o seguinte. Tudo o que existe dentro do modelo serve para deixar essa previsão melhor.

### 2. O que é um token?

Um pedaço de texto, que pode ser uma palavra inteira, parte de uma palavra (subpalavra) ou uma pontuação. O texto de entrada é dividido em tokens, e cada token corresponde a um número (seu índice no vocabulário do modelo).

```
"aprendendo LLMs"  →  ["aprend", "endo", " LL", "Ms"]  →  [IDs inteiros]
```

*(A divisão exata depende do tokenizador de cada modelo.)*

---

## Embeddings e posição

### 3. O que é o embedding e de onde vêm esses números?

O embedding é o **vetor de números** que representa um token. Cada token do vocabulário tem o seu, guardado numa grande tabela (a matriz de embeddings).

- No início do treinamento esses vetores são **aleatórios**.
- Durante o treinamento eles são **ajustados**, como todos os outros pesos do modelo.
- Com o ajuste, palavras com significado ou uso parecido acabam com vetores **próximos**.

O embedding é o primeiro \( x \) do token: ele carrega a informação básica daquela palavra **isolada**, ainda sem contexto.

### 4. Como o modelo sabe a ordem das palavras?

Sozinho, o mecanismo de atenção não percebe a ordem. Por isso o modelo soma ao embedding (ou aplica de outra forma, como no RoPE) uma informação de **posição**. Assim "o cão mordeu o homem" e "o homem mordeu o cão" ficam com representações diferentes.

---

## Passagem pelas camadas

### 5. O que acontece quando o vetor passa pelas camadas?

O modelo tem várias camadas empilhadas, de dezenas a centenas, dependendo do tamanho. Em cada uma, o vetor de cada token é **refinado** com informação dos outros tokens.

```
Embedding + Posição
        ↓
   Camada 1
        ↓
   Camada 2
        ↓
      ...
        ↓
  Camada final
```

Quanto mais camadas o token atravessa, mais contexto ele absorve.

### 6. O que é o x em cada camada?

É o vetor **atual** do token naquele ponto do caminho:

- Na primeira camada, \( x \) é o embedding somado à posição.
- Nas camadas seguintes, \( x \) é a **saída da camada anterior**.

Ou seja, o mesmo token vai tendo um \( x \) cada vez mais rico, camada após camada.

---

## Atenção

### 7. O que são Q, K e V?

São três versões do vetor atual \( x \) do token, cada uma com um papel:

$$
\begin{aligned}
Q &= x \, W_Q \quad \text{(Query: o que estou procurando?)} \\
K &= x \, W_K \quad \text{(Key: o que eu ofereço?)} \\
V &= x \, W_V \quad \text{(Value: a informação que carrego)}
\end{aligned}
$$

A Query de um token é comparada com as Keys dos outros para decidir **em quem prestar atenção**, e os Values são o **conteúdo** que efetivamente é passado adiante.

### 8. De onde vêm as matrizes W_Q, W_K e W_V? Elas são neurônios?

São **pesos aprendidos**. Começam aleatórias e são treinadas junto com o resto do modelo. Cada uma é uma projeção linear, então dá para pensar nelas como os pesos dos neurônios dessa projeção: cada coluna da matriz funciona como um neurônio linear que recebe \( x \) e produz um número.

Cada camada tem as **suas próprias** \( W_Q, W_K, W_V \) (e, com várias cabeças de atenção, cada cabeça tem um conjunto).

### 9. Como a atenção calcula o novo vetor do token?

Em três passos:

1. **Scores:** a Query do token atual faz o produto escalar com as Keys de todos os tokens anteriores e dele mesmo. Cada resultado indica o quanto aquele token é relevante.
2. **Softmax:** os scores viram pesos positivos que somam 1 (como porcentagens).
3. **Média ponderada:** os Values são combinados usando esses pesos.

Na forma compacta, com a escala por \( \sqrt{d_k} \) usada na prática para estabilizar o softmax:

$$
\text{Atenção}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

O resultado é um **novo vetor** para o token, enriquecido com a informação dos tokens que importam para ele.

**Exemplo intuitivo:** em "O gato subiu no telhado porque **ele** estava com medo", a Query de "ele" tende a dar score alto para a Key de "gato", e o novo vetor de "ele" passa a carregar informação de "gato".

### 10. Por que um token só olha para os anteriores?

Porque o modelo é treinado para prever o **próximo** token. Se um token pudesse ver os que vêm depois, estaria "colando" a resposta. Uma **máscara causal** zera a atenção para tokens futuros, então cada posição só usa ela mesma e o que veio antes.

---

## Feed-forward e conexão residual

### 11. O que faz a rede feed-forward?

Depois da atenção, o vetor de cada token passa por uma pequena rede neural, normalmente duas camadas lineares com uma ativação não linear no meio:

$$
\text{FFN}(x) = W_2 \, \sigma(W_1 x)
$$

Ela processa cada token **individualmente**, sem olhar para os outros. Se a atenção é onde os tokens trocam informação, o feed-forward é onde cada token "pensa sozinho" sobre o que recebeu.

### 12. O que é a conexão residual e por que ela importa?

Em cada subcamada (atenção e feed-forward), a saída é **somada** à entrada:

$$
\text{saída} = x + \text{transformação}(x)
$$

Assim cada subcamada **acrescenta** informação em vez de substituir tudo. Isso facilita o treinamento de redes profundas, porque o sinal e o gradiente fluem pelo atalho da soma, e evita que a informação original do token se perca ao longo das camadas.

---

## Saída e treinamento

### 13. Como o vetor final vira o próximo token?

1. O vetor final do **último token** é multiplicado por uma matriz de saída (muitas vezes a mesma matriz de embeddings, transposta).
2. Isso gera um número para cada token do vocabulário: os **logits**.
3. O softmax transforma os logits em **probabilidades**.
4. O modelo escolhe o próximo token, pegando o mais provável (determinístico) ou sorteando de acordo com as probabilidades.

### 14. Como os pesos são treinados?

Tudo é treinado **de ponta a ponta**, ao mesmo tempo:

- matriz de embeddings
- \( W_Q, W_K, W_V \) (e a projeção de saída da atenção) de cada camada
- pesos das redes feed-forward
- camada final de saída

Durante o treino, o modelo lê texto real e, em cada posição, tenta prever o token seguinte. O erro (perda de *cross-entropy*) mede o quanto a probabilidade dada ao token correto ficou baixa. O backpropagation calcula como cada peso contribuiu para o erro, e o otimizador ajusta todos um pouco. Repetido bilhões de vezes, isso faz os embeddings ganharem significado e as matrizes de atenção aprenderem quais relações entre tokens importam.

### 15. Como fica o caminho completo de um token?

```
Token → Embedding (+ posição)
      → [Camada 1: Attention (Q·K → softmax → ponderação dos V) + Feed-Forward]
      → [Camada 2: ...]
      → ...
      → [Camada N]
      → Vetor final → Logits → Probabilidades → Próximo token
```

Veja o `README.md` para o resumo corrido e `docs/02-atencao.md` para a atenção com formatos de tensores.
