import os

from openai import OpenAI


def generate_answer(question: str, context: list[dict]) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set")

    context_text = "\n\n".join(item["text"] for item in context)
    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer questions using only the provided context. "
                    "If the answer is not in the context, say you cannot determine it from the uploaded documents."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_text}\n\nQuestion:\n{question}"
                ),
            },
        ],
    )

    return response.choices[0].message.content.strip()
