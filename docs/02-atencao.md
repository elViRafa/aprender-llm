# 02 — Self-attention em detalhe

Para uma cabeça, com `X` de formato `[n, d_model]`:

```
Q = X·W_q    K = X·W_k    V = X·W_v        # [n, d_k]
S = Q·Kᵀ / √d_k                            # [n, n] pontuações
S = S + M     (M[i][j] = -∞ se j > i)      # máscara causal
A = softmax(S, por linha)                  # [n, n] pesos
Y = A·V                                    # [n, d_k]
```

- **Por que `√d_k`?** Sem isso os produtos crescem com a dimensão e o softmax satura, matando o gradiente.
- **Multi-head:** `h` cabeças em paralelo com `d_k = d_model / h`; saídas concatenadas e projetadas por `W_o`.
- **GQA/MQA:** variações em que várias cabeças de query compartilham as mesmas K/V, para reduzir o KV cache.
- **Custo:** `O(n²)` em memória e tempo no tamanho do contexto — motivação para FlashAttention, janelas deslizantes etc.

## Intuição

Cada token "pergunta" (Q) algo, compara com o que os anteriores "anunciam" (K) e recebe uma mistura ponderada do conteúdo deles (V). Ex.: em "O gato subiu no telhado porque **ele**…", uma cabeça pode aprender a fazer "ele" prestar atenção em "gato".
