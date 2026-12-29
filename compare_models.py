"""Answer the same questions from the same retrieved context with several models."""
import os
import time
from pathlib import Path

import pandas as pd

from rag import QUESTIONS, Retriever, complete, context_of, load_nodes

LOCAL_MODELS = {  # name: (Hugging Face repo, GGUF file, prompt template)
    "TinyLlama-1.1B": ("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
                       "<|user|>\n{p}</s>\n<|assistant|>\n"),
    "Phi-2": ("TheBloke/phi-2-GGUF", "phi-2.Q4_K_M.gguf", "Instruct: {p}\nOutput:"),
    "Mistral-7B": ("TheBloke/Mistral-7B-Instruct-v0.2-GGUF", "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
                   "[INST] {p} [/INST]"),
}
PROMPT = ("Answer the question using only the context. If the answer is not there, say so. "
          "Be brief.\n\nContext:\n{context}\n\nQuestion: {question}")


def local(repo, filename, template):
    from llama_cpp import Llama
    llm = Llama.from_pretrained(repo_id=repo, filename=filename, n_ctx=2048, n_gpu_layers=-1, verbose=False)

    def answer(prompt):
        out = llm(template.format(p=prompt), max_tokens=120, temperature=0,
                  stop=["</s>", "<|user|>", "Instruct:", "[INST]"])
        return out["choices"][0]["text"].strip()

    return answer


def gemini():
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return lambda prompt: client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=prompt).text.strip()


def main():
    Path("results").mkdir(exist_ok=True)
    retriever = Retriever(load_nodes(chunk_size=256, overlap=20), "BGE-small")
    contexts = {q: context_of(retriever.rerank(q, retriever.hybrid(q, 3), 3)) for q in QUESTIONS}
    models = {name: (lambda spec=spec: local(*spec)) for name, spec in LOCAL_MODELS.items()}
    if os.environ.get("GEMINI_API_KEY"):
        models["Gemini"] = gemini
    rows = []
    for name, load in models.items():
        answer = load()
        for q, expected in QUESTIONS.items():
            start = time.time()
            text = answer(PROMPT.format(context=contexts[q], question=q))
            rows.append({"model": name, "question": q, "answer": text,
                         "seconds": round(time.time() - start, 1),
                         "contains_expected": complete(text, expected)})
            print(rows[-1], flush=True)
        del answer
        pd.DataFrame(rows).to_csv("results/model_answers.csv", index=False)
    summary = pd.DataFrame(rows).groupby("model", sort=False).agg(
        contains_expected=("contains_expected", "sum"), avg_seconds=("seconds", "mean")).round(1)
    summary.to_csv("results/model_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
