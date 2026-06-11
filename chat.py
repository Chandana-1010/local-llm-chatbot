import chainlit as cl
from ctransformers import AutoModelForCausalLM


def get_prompt(instruction: str, history: list) -> str:
    system = (
        "You are a helpful AI assistant. "
        "Answer in a short and concise way."
    )

    prompt = f"""### System:
{system}

"""

    if history:
        prompt += "### Conversation History:\n"
        for h in history:
            prompt += f"{h}\n"
        prompt += "\n"

    prompt += f"""### User:
{instruction}

### Assistant:
"""

    return prompt


@cl.on_chat_start
def on_chat_start():
    llm = AutoModelForCausalLM.from_pretrained(
        ".",
        model_file="orca-mini-3b.q4_0.gguf",
        model_type="llama"
    )

    cl.user_session.set("llm", llm)
    cl.user_session.set("history", [])


@cl.on_message
async def on_message(message: cl.Message):
    llm = cl.user_session.get("llm")
    history = cl.user_session.get("history")

    if history is None:
        history = []

    prompt = get_prompt(message.content, history)

    # safer + non-blocking call
    response = await cl.make_async(llm)(prompt)

    history.append(f"User: {message.content}")
    history.append(f"Assistant: {response}")

    cl.user_session.set("history", history)

    await cl.Message(content=response).send()
