"""Demo mínima: mostra os tokens, os top-10 candidatos ao próximo token e gera texto.

pip install torch transformers
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELO = "gpt2"
PROMPT = "The cat climbed onto the"
TEMPERATURA = 1.0

tok = AutoTokenizer.from_pretrained(MODELO)
model = AutoModelForCausalLM.from_pretrained(MODELO).eval()

ids = tok(PROMPT, return_tensors="pt").input_ids
print("Tokens:", [tok.decode(i) for i in ids[0]])
print("IDs:   ", ids[0].tolist())

with torch.no_grad():
    logits = model(ids).logits          # [1, n, vocab]
ultimo = logits[0, -1] / TEMPERATURA    # só a última posição importa
probs = torch.softmax(ultimo, dim=-1)

top = torch.topk(probs, 10)
print("\nTop-10 próximos tokens:")
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode(i)!r:>12}  {p.item():.3f}")

# Loop autoregressivo (o generate usa KV cache internamente)
saida = model.generate(ids, max_new_tokens=20, do_sample=True,
                       temperature=0.8, top_p=0.95,
                       pad_token_id=tok.eos_token_id)
print("\nGerado:", tok.decode(saida[0]))
