# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import yaml
from openai import OpenAI


def test_glm_loop_streamed_generation(config):
    """Exercise the deployed TP8/PP2 endpoint with both OpenAI completion modes."""
    if config is None or Path(config).name != "GLM-5.4.yaml":
        pytest.skip("Pass --config tests/e2e/models/configs/GLM-5.4.yaml for a deployed GLM loop server")
    settings = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    model = settings["model_name"]
    request = dict(settings["generation"])
    min_tokens = request.pop("min_tokens")
    with OpenAI(base_url=settings["endpoint"], api_key="unused", timeout=120.0, max_retries=0) as client:
        assert model in {entry.id for entry in client.models.list().data}
        response = client.completions.create(model=model, extra_body={"min_tokens": min_tokens}, **request)
        assert response.choices[0].text and response.usage.completion_tokens >= min_tokens
        with client.completions.create(
            model=model, stream=True, extra_body={"min_tokens": min_tokens}, **request
        ) as stream:
            streamed = "".join(choice.text for chunk in stream for choice in chunk.choices)
        assert streamed == response.choices[0].text
