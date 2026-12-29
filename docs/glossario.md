# Glossário

- **Token** — unidade de texto do vocabulário do modelo.
- **Embedding** — vetor denso que representa um token.
- **d_model** — dimensão do residual stream.
- **Residual stream** — o vetor por token que atravessa todas as camadas.
- **Atenção causal** — atenção que só olha para tokens anteriores.
- **Cabeça (head)** — uma instância independente de atenção.
- **MLP / FFN** — rede feed-forward por posição dentro do bloco.
- **MoE** — Mixture of Experts, vários MLPs com roteamento por token.
- **RoPE** — codificação posicional por rotação de Q e K.
- **Logits** — pontuações brutas por token antes do softmax.
- **Temperatura** — divisor dos logits que controla aleatoriedade.
- **Top-k / Top-p** — filtros de amostragem.
- **KV cache** — chaves e valores guardados para acelerar a geração.
- **Janela de contexto** — número máximo de tokens que o modelo enxerga.
- **Cross-entropy** — perda usada para treinar a previsão do próximo token.
