from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_NAME = "gpt2"

# Cargar tokenizer y modelo una sola vez (eficiencia)
# - tokenizer convierte texto a IDs de tokens y viceversa
# - model infiere logits para predicción causal (siguiente token)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)


def topk_for_prompt(prompt: str, k: int = 10):
    """Devuelve los k tokens más probables para el siguiente token de un prompt.

    Retorna una lista de tuplas (token_str, probabilidad_float).
    """
    # Tokenizar el prompt y obtener el tensor de entrada
    # ejemplo: "What is the capital of France?" -> input_ids tensor 1×N
    inputs = tokenizer(prompt, return_tensors="pt")

    # Inferencia sin cálculo de gradiente para ahorrar memoria y tiempo
    with torch.no_grad():
        outputs = model(**inputs)

    # outputs.logits es [batch_size, seq_len, vocab_size]
    # Queremos logits del siguiente token tras el prompt, es decir, la última posición.
    logits = outputs.logits
    next_token_logits = logits[0, -1]

    # Convertir logits a probabilidades con softmax
    probs = torch.softmax(next_token_logits, dim=-1)

    # Buscar los top-k tokens más probables
    top = torch.topk(probs, k)

    results = []
    for token_id, prob in zip(top.indices, top.values):
        token_str = tokenizer.decode(int(token_id))
        # Guardar token y probabilidad en float
        results.append((token_str, float(prob.item())))

    return results


if __name__ == "__main__":
    prompt = "What is the capital of France?"
    top10 = topk_for_prompt(prompt)
    print("Prompt:", prompt)
    for token, prob in top10:
        print(repr(token), prob)
