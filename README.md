# Aprender LLM

Projeto de estudo sobre como uma LLM funciona por dentro, do token de entrada até a previsão do próximo token.

---

**Resumo do funcionamento de uma LLM**  
*Do token de entrada até a previsão do próximo token*

Uma LLM (Large Language Model) é um modelo que recebe uma sequência de tokens e prevê, um por um, qual deve ser o próximo token. Tudo o que ela faz internamente existe para melhorar essa previsão. Abaixo está o caminho completo, baseado no que conversamos e com os pontos necessários preenchidos e corrigidos.

### 1. Da palavra ao vetor inicial (Embedding)

O texto é primeiro dividido em **tokens** (pedaços de palavras ou subpalavras).  
Cada token é transformado em um vetor de números — o **embedding**.

- No início do treinamento esses vetores são aleatórios.
- Durante o treinamento eles são ajustados (assim como todos os outros pesos do modelo) para que palavras com significados ou usos parecidos fiquem com vetores próximos.
- O embedding é o primeiro \( x \) do token. Ele carrega a informação básica daquela palavra isolada.

Além do embedding, o modelo soma (ou adiciona de outra forma) uma informação de **posição**, para que ele saiba a ordem das palavras na frase.

### 2. Passagem pelas camadas

O modelo tem várias camadas empilhadas (dezenas ou centenas, dependendo do tamanho).  
Em cada camada o vetor de cada token é refinado, recebendo informação dos outros tokens.

O fluxo é:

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

O vetor que sai de uma camada se torna a entrada (\( x \)) da próxima camada.  
Por isso, quanto mais camadas o token atravessa, mais contexto ele absorve.

### 3. O que acontece dentro de uma camada

Cada camada faz basicamente duas coisas principais:

#### a) Atenção (Attention)

Para cada token o modelo calcula três versões do seu vetor atual \( x \), usando três matrizes de pesos aprendidas:

\[
\begin{align*}
Q &= x \times W_Q \quad \text{(Query — “o que estou procurando?”)} \\
K &= x \times W_K \quad \text{(Key — “o que eu ofereço?”)} \\
V &= x \times W_V \quad \text{(Value — “a informação que carrego”)}
\end{align*}
\]

Essas matrizes \( W_Q \), \( W_K \) e \( W_V \) começam aleatórias e são treinadas junto com o resto do modelo. Elas são os pesos das projeções lineares (equivalente aos pesos dos neurônios dessas projeções).

Depois:

1. A Query do token atual faz o produto escalar com as Keys de todos os tokens anteriores (e de si mesmo).  
   Isso gera um **score** de similaridade para cada token.
2. Os scores passam por **softmax**, virando pesos (porcentagens que somam 1).
3. Faz-se a média ponderada dos Values usando esses pesos.

O resultado é um **novo vetor** para o token, agora enriquecido com informação dos tokens relevantes.

#### b) Rede Feed-Forward

Depois da atenção, o novo vetor passa por uma pequena rede neural (geralmente duas camadas lineares com uma ativação no meio).  
Essa parte processa a informação de forma individual, sem olhar para os outros tokens.

#### Conexão residual (importante)

Em cada subcamada (atenção e feed-forward) o modelo soma a entrada original com a saída:

\[
\text{saída} = x + \text{transformação}(x)
\]

Isso ajuda o treinamento e permite que a informação flua melhor entre as camadas.

### 4. Da última camada até o próximo token

Depois de todas as camadas, o vetor final do último token é multiplicado por uma matriz de saída (muitas vezes compartilhada com a matriz de embeddings).  
Isso gera um número para cada palavra do vocabulário — os **logits**.

Aplica-se softmax nesses números para obter probabilidades.  
O modelo então escolhe o próximo token (de forma determinística ou amostrando de acordo com as probabilidades).

### 5. Geração e o papel do KV Cache

Na prática a geração ocorre em duas fases:

- **Prefill**: processa todo o prompt de uma vez e calcula (e guarda) os Keys e Values de todos os tokens.
- **Decode**: gera um token por vez. Para cada novo token só calcula seu próprio Q, K e V e usa o KV Cache já armazenado dos tokens anteriores.  
  Isso evita recalcular tudo do zero a cada passo.

O KV Cache é exatamente o armazenamento dos Keys e Values já calculados, permitindo que o modelo continue a prever o próximo token de forma eficiente.

### Visão geral do caminho de um token

```
Token → Embedding (+ posição)
      → [Camada 1: Attention (Q·K → softmax → ponderação dos V) + Feed-Forward]
      → [Camada 2: ...]
      → ...
      → [Camada N]
      → Vetor final → Logits → Probabilidades → Próximo token
```

Todo esse processo é treinado de ponta a ponta: embeddings, matrizes \( W_Q/W_K/W_V \), pesos das camadas feed-forward e a camada final são ajustados juntos para que o modelo fique cada vez melhor em prever o próximo token.

Esse é o caminho completo, do token de entrada até a saída do próximo token, de acordo com o que conversamos e com os detalhes necessários para ficar correto e claro.

---

## Estrutura do projeto

```
aprender-llm/
├── README.md                     ← resumo principal (acima)
├── docs/
│   ├── resumo-complementar.md    ← versão técnica (RoPE, multi-head, MoE, amostragem)
│   ├── 01-pipeline-completo.md   ← o caminho do token com formatos de tensores
│   ├── 02-atencao.md             ← self-attention em detalhe
│   ├── 03-treino-vs-inferencia.md
│   └── glossario.md
├── exemplos/
│   └── proximo_token.py          ← demo mínima com Hugging Face (GPT-2)
└── notas/
    └── perguntas.md              ← dúvidas e anotações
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
