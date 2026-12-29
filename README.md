# Aprender LLM

Projeto de estudo sobre como um **Large Language Model (LLM)** funciona por dentro — do texto de entrada até a previsão do próximo token.

## Estrutura

```
aprender-llm/
├── README.md                    ← este arquivo (resumo completo)
├── docs/
│   ├── 01-pipeline-completo.md  ← o caminho do token, passo a passo
│   ├── 02-atencao.md            ← self-attention em detalhe
│   ├── 03-treino-vs-inferencia.md
│   └── glossario.md
├── exemplos/
│   └── proximo_token.py         ← demo mínima com Hugging Face (GPT-2)
└── notas/
    └── perguntas.md             ← suas dúvidas e anotações
```

---

## Resumo: do token de entrada à previsão do próximo token

Um LLM é, no fundo, uma função que recebe uma sequência de tokens e devolve uma **distribuição de probabilidade sobre qual será o próximo token**. Tudo o que parece "conversa" é essa operação repetida em loop.

### 1. Tokenização (texto → IDs)

O texto é quebrado em **tokens** por um tokenizador (normalmente BPE, WordPiece ou SentencePiece). Um token pode ser uma palavra, um pedaço de palavra ou pontuação.

```
"Olá, mundo"  →  ["Ol", "á", ",", " mundo"]  →  [4321, 812, 11, 9034]
```

Cada token vira um número inteiro, seu índice num **vocabulário** fixo (tipicamente 32k–200k entradas).

### 2. Embedding (IDs → vetores)

Cada ID é usado para buscar uma linha numa **matriz de embeddings** `E` de formato `[vocab_size × d_model]`. O resultado é um vetor denso (ex.: 4096 números) que representa o token.

Como o Transformer não tem noção de ordem por si só, soma-se (ou aplica-se) uma **informação de posição**: embeddings posicionais aprendidos, senoidais, ou — nos modelos modernos — **RoPE** (rotary position embedding), aplicado dentro da atenção.

Resultado: uma matriz `X` de formato `[n_tokens × d_model]`, o **residual stream**.

### 3. Pilha de blocos Transformer (decoder-only)

O residual stream passa por `N` blocos idênticos (ex.: 32, 80…). Cada bloco faz:

```
x = x + Atenção(Norm(x))     # tokens trocam informação entre si
x = x + MLP(Norm(x))         # cada token é processado individualmente
```

- **Norm**: LayerNorm ou RMSNorm, estabiliza os valores.
- **Conexões residuais** (`x + ...`): cada camada *adiciona* informação ao fluxo, em vez de substituí-lo.

#### 3a. Self-attention (causal)

Para cada token, o modelo calcula três projeções lineares:

- **Q (query)** — "o que estou procurando?"
- **K (key)** — "o que eu ofereço?"
- **V (value)** — "a informação que eu passo adiante"

```
Atenção(Q, K, V) = softmax( (Q·Kᵀ) / √d_k  +  máscara_causal ) · V
```

- `Q·Kᵀ` mede o quanto cada token é relevante para cada outro.
- A **máscara causal** impede que um token "veja" tokens futuros — essencial para prever o próximo.
- O softmax transforma as pontuações em pesos que somam 1; os vetores `V` são misturados com esses pesos.
- **Multi-head**: isso é feito em paralelo em várias "cabeças" (ex.: 32), cada uma aprendendo um tipo de relação (sintaxe, correferência, posição…). Os resultados são concatenados e projetados de volta para `d_model`.

#### 3b. MLP / Feed-forward

Uma rede de duas (ou três, no SwiGLU) camadas aplicada a cada posição: expande para ~4× `d_model`, aplica não-linearidade (GELU/SiLU) e projeta de volta. É onde se acredita que boa parte do "conhecimento factual" fica armazenada. Em modelos **MoE** (Mixture of Experts), há vários MLPs e um roteador escolhe alguns por token.

### 4. Cabeça de saída (vetor → logits)

Depois do último bloco e de uma norma final, pega-se **o vetor da última posição** e multiplica-se por uma matriz de saída `[d_model × vocab_size]` (muitas vezes a transposta de `E`, *weight tying*).

O resultado são os **logits**: uma pontuação bruta para **cada token do vocabulário**.

### 5. Softmax (logits → probabilidades)

```
p(token_i) = exp(logit_i / T) / Σ_j exp(logit_j / T)
```

`T` é a **temperatura**: `T < 1` deixa a distribuição mais "pontuda" (conservadora), `T > 1` mais plana (criativa).

### 6. Amostragem (decodificação)

Escolhe-se o próximo token a partir da distribuição:

| Estratégia | Como funciona |
|---|---|
| Greedy | pega sempre o mais provável |
| Top-k | sorteia entre os `k` mais prováveis |
| Top-p (nucleus) | sorteia entre o menor conjunto cuja soma ≥ `p` |
| Beam search | mantém várias sequências candidatas |

Penalidades de repetição e outros filtros podem ser aplicados antes do sorteio.

### 7. Loop autoregressivo

O token escolhido é **anexado à entrada** e o processo se repete até um token de fim (`<eos>`) ou limite de tamanho.

Para não recalcular tudo a cada passo, guarda-se o **KV cache**: as chaves e valores de todos os tokens anteriores em cada camada. Assim cada novo passo só processa o token novo — por isso a primeira resposta (prefill) é mais lenta e os tokens seguintes (decode) saem num ritmo constante.

---

## Treino em uma frase

O modelo é treinado com **next-token prediction**: dado um texto real, em cada posição ele prevê o próximo token e a perda é a **cross-entropy** entre a previsão e o token verdadeiro. O gradiente ajusta todos os pesos (embeddings, atenção, MLPs) via backpropagation. Depois vêm fases como **SFT** (ajuste com exemplos de instrução) e **RLHF/DPO** (alinhamento com preferências). Veja `docs/03-treino-vs-inferencia.md`.

## Diagrama

```mermaid
flowchart LR
  A[Texto] --> B[Tokenizador]
  B --> C[IDs]
  C --> D[Embedding + posição]
  D --> E[N × bloco Transformer<br/>Atenção + MLP]
  E --> F[Norm final]
  F --> G[Projeção p/ vocabulário<br/>logits]
  G --> H[Softmax / temperatura]
  H --> I[Amostragem]
  I --> J[Próximo token]
  J -->|anexa e repete| C
```

## Como rodar o exemplo

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install torch transformers
python exemplos/proximo_token.py
```

## Próximos passos de estudo

- [ ] Rodar `exemplos/proximo_token.py` e variar temperatura / top-k
- [ ] Ler *Attention Is All You Need* (Vaswani et al., 2017)
- [ ] Assistir *Let's build GPT* (Andrej Karpathy)
- [ ] Implementar uma atenção causal do zero em NumPy
- [ ] Explorar o KV cache medindo tempo de prefill vs decode
