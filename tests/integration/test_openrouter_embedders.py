import httpx2
import numpy as np

from scenetiq.infrastructure.models.openrouter_embedders import OpenRouterCaptionEmbedder
from tests.support.openrouter import embeddings, served_client


def test_batches_come_back_in_order() -> None:
    texts = [str(number) for number in range(1, 201)]

    def answer(body: dict) -> httpx2.Response:
        return httpx2.Response(200, json=embeddings(*([float(t), 1.0] for t in body["input"])))

    with served_client(answer) as (client, requests):
        vectors = OpenRouterCaptionEmbedder(client).encode_documents(texts)
    np.testing.assert_allclose(vectors[:, 0] / vectors[:, 1], range(1, 201), rtol=1e-4)
    assert len(requests) == 4
