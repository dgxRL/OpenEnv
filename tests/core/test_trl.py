from __future__ import annotations

from types import SimpleNamespace

import pytest

from openenv.trl import generate_rollout_completions


class FakeProcessingClass:
    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return "|".join(str(token_id) for token_id in token_ids)


def make_trainer(*, vllm_mode: str, client=None, llm=None):
    return SimpleNamespace(
        use_vllm=True,
        vllm_mode=vllm_mode,
        temperature=0.7,
        top_k=50,
        min_p=None,
        max_completion_length=32,
        repetition_penalty=None,
        top_p=0.9,
        processing_class=FakeProcessingClass(),
        args=SimpleNamespace(
            generation_kwargs=None,
            vllm_enable_sleep_mode=False,
        ),
        vllm_generation=SimpleNamespace(
            vllm_client=client,
            llm=llm,
            tp_group="tp-group",
            structured_outputs_regex=None,
        ),
        vllm_tensor_parallel_size=1,
        chat_template_kwargs={"foo": "bar"},
        tools=[{"name": "tool"}],
        chat_template="template",
    )


def test_generate_rollout_completions_server_uses_generate():
    calls = {}

    class FakeClient:
        def generate(self, *, prompts, **kwargs):
            calls["prompts"] = prompts
            calls["kwargs"] = kwargs
            return {
                "prompt_ids": [[1, 2]],
                "completion_ids": [[3, 4]],
                "logprobs": [[-0.1, -0.2]],
            }

    trainer = make_trainer(vllm_mode="server", client=FakeClient())
    output = generate_rollout_completions(trainer, ["prompt"])

    assert output == [
        {
            "prompt_ids": [1, 2],
            "completion_ids": [3, 4],
            "logprobs": [-0.1, -0.2],
            "text": "3|4",
        }
    ]
    assert calls["prompts"] == ["prompt"]
    assert calls["kwargs"]["n"] == 1
    assert calls["kwargs"]["temperature"] == 0.7


def test_generate_rollout_completions_server_detects_chat_prompts():
    calls = {}

    class FakeClient:
        def chat(self, *, messages, **kwargs):
            calls["messages"] = messages
            calls["kwargs"] = kwargs
            return {
                "prompt_ids": [[10]],
                "completion_ids": [[11, 12]],
                "logprobs": [[-1.0, -2.0]],
            }

    trainer = make_trainer(vllm_mode="server", client=FakeClient())
    prompts = [[{"role": "user", "content": "hi"}]]
    output = generate_rollout_completions(trainer, prompts)

    assert output[0]["text"] == "11|12"
    assert calls["messages"] == prompts
    assert calls["kwargs"]["chat_template"] == "template"
    assert calls["kwargs"]["tools"] == [{"name": "tool"}]


def test_generate_rollout_completions_colocate_formats_outputs(monkeypatch):
    monkeypatch.setattr(
        "openenv.trl._build_colocate_sampling_params",
        lambda trainer, overrides, logprobs=True: {
            "trainer": trainer,
            "overrides": overrides,
            "logprobs": logprobs,
        },
    )

    class FakeLogprob:
        def __init__(self, logprob):
            self.logprob = logprob

    class FakeSequence:
        token_ids = [7, 8]
        logprobs = [{7: FakeLogprob(-0.3)}, {8: FakeLogprob(-0.4)}]
        text = "generated text"

    class FakeRequest:
        prompt_token_ids = [5, 6]
        outputs = [FakeSequence()]

    class FakeLLM:
        def generate(self, prompts, *, sampling_params, use_tqdm):
            assert prompts == ["prompt"]
            assert sampling_params["logprobs"] is True
            assert use_tqdm is False
            return [FakeRequest()]

    trainer = make_trainer(vllm_mode="colocate", llm=FakeLLM())
    output = generate_rollout_completions(trainer, ["prompt"])

    assert output == [
        {
            "prompt_ids": [5, 6],
            "completion_ids": [7, 8],
            "logprobs": [-0.3, -0.4],
            "text": "generated text",
        }
    ]


def test_generate_rollout_completions_requires_vllm():
    trainer = SimpleNamespace(use_vllm=False)

    with pytest.raises(RuntimeError, match="require vLLM"):
        generate_rollout_completions(trainer, ["prompt"])
