"""Real Ollama call. Skips cleanly when Ollama is unreachable or the model is not pulled (e.g. in CI)."""

from decimal import Decimal

import pytest
from aletheia_model import LLMClient, Message, OllamaChat, default_price_table

pytestmark = pytest.mark.integration


@pytest.fixture
def ollama() -> OllamaChat:
    chat = OllamaChat(timeout=120.0)
    if not chat.is_reachable():
        pytest.skip(f"Ollama is not reachable at {chat.base_url}")
    if not chat.has_model():
        pytest.skip(f"model {chat.model_id} is not pulled")
    return chat


async def test_SRS_6_4_ollama_integration_streams_short_answer_with_zero_cost(ollama: OllamaChat) -> None:
    # A cold start loads the 7B model into VRAM, which can exceed the production 10 s first-token limit.
    client = LLMClient(
        ollama, prices=default_price_table(), first_token_timeout_s=120.0, total_timeout_s=180.0
    )
    messages = [Message(role="user", content="Say OK")]

    chunks = [c async for c in client.stream(messages, max_tokens=16, temperature=0.0)]

    text = "".join(c.text for c in chunks)
    final = chunks[-1]
    assert text.strip() != ""
    assert final.done
    assert final.usage is not None
    assert final.usage.input_tokens > 0
    assert final.usage.output_tokens > 0
    assert final.cost_eur == Decimal(0)  # local model: FR-OBS-02 price table says 0
