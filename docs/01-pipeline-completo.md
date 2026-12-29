# 01 — O pipeline completo, com formatos de tensores

Exemplo com `d_model = 768`, `vocab = 50257`, `n_heads = 12`, `N = 12` (GPT-2 small), entrada de `n` tokens.

| Etapa | Operação | Formato |
|---|---|---|
| Texto | `"O gato subiu no"` | string |
| Tokenização | BPE | `[n]` inteiros |
| Embedding | `E[ids]` | `[n, 768]` |
| + posição | `+ P[0..n)` (ou RoPE na atenção) | `[n, 768]` |
| Bloco × 12 | atenção causal + MLP, com residual | `[n, 768]` |
| Norm final | LayerNorm | `[n, 768]` |
| Última posição | `x[-1]` | `[768]` |
| LM head | `x[-1] · Eᵀ` | `[50257]` logits |
| Softmax | `/T`, normaliza | `[50257]` probabilidades |
| Amostragem | greedy / top-k / top-p | 1 token |

Na inferência, o token escolhido entra de novo como entrada (loop autoregressivo), reaproveitando o **KV cache**.

## Pontos que costumam confundir

- O modelo calcula logits para **todas** as posições, mas na geração só a última importa. No treino, todas são usadas (cada posição prevê a seguinte).
- O modelo não "lembra" a conversa: o histórico inteiro é reenviado como tokens a cada turno, limitado pela **janela de contexto**.
- Não existe uma "resposta" planejada inteira: cada token é escolhido um por vez, condicionado em tudo o que veio antes.
