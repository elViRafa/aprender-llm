# 03 — Treino vs inferência

| | Treino (pré-treino) | Inferência |
|---|---|---|
| Entrada | texto real inteiro | prompt + tokens já gerados |
| Saída usada | logits de **todas** as posições | logits da **última** posição |
| Paralelismo | todas as posições de uma vez (teacher forcing) | um token por passo |
| Objetivo | minimizar cross-entropy do próximo token | amostrar o próximo token |
| Pesos | atualizados (backprop) | congelados |
| Cache | não precisa | KV cache |

## Fases típicas

1. **Pré-treino (CPT)** — trilhões de tokens, next-token prediction.
2. **SFT** — pares instrução → resposta; mesma perda, só nos tokens da resposta.
3. **Alinhamento** — RLHF (modelo de recompensa + PPO), DPO, ou similares.
4. **Ajustes eficientes** — LoRA/QLoRA treinam poucos parâmetros extras.
5. **Quantização / export** — ex.: GGUF para rodar localmente com llama.cpp/Ollama.
