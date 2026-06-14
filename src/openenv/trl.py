"""TRL integration helpers owned by OpenEnv.

This module keeps OpenEnv examples off TRL's internal experimental import path.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any


def _profiling_context(trainer: Any, name: str):
    if not hasattr(trainer, "state"):
        del name
        return nullcontext()
    try:
        from trl.extras.profiling import profiling_context
    except ImportError:
        del trainer, name
        return nullcontext()
    try:
        return profiling_context(trainer, name)
    except AttributeError:
        return nullcontext()


def _is_chat_prompt(prompt: Any) -> bool:
    if isinstance(prompt, list):
        return not prompt or all(isinstance(message, dict) and "role" in message for message in prompt)
    if isinstance(prompt, dict):
        return "role" in prompt
    return False


def _build_base_generation_kwargs(
    trainer: Any,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    generation_kwargs: dict[str, Any] = {
        "n": 1,
        "temperature": trainer.temperature,
        "top_k": trainer.top_k,
        "min_p": 0.0 if trainer.min_p is None else trainer.min_p,
        "max_tokens": trainer.max_completion_length,
    }
    if trainer.repetition_penalty is not None:
        generation_kwargs["repetition_penalty"] = trainer.repetition_penalty
    if trainer.top_p is not None:
        generation_kwargs["top_p"] = trainer.top_p

    trainer_generation_kwargs = getattr(trainer.args, "generation_kwargs", None)
    if trainer_generation_kwargs is not None:
        generation_kwargs.update(trainer_generation_kwargs)

    if overrides is not None:
        generation_kwargs.update(overrides)

    generation_kwargs = {
        key: value for key, value in generation_kwargs.items() if value is not None
    }
    if generation_kwargs.get("n", 1) != 1:
        raise ValueError("generate_rollout_completions expects n=1.")
    return generation_kwargs


def _build_colocate_sampling_params(
    trainer: Any,
    overrides: dict[str, Any] | None = None,
    *,
    logprobs: bool = True,
):
    try:
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
    except ImportError as exc:
        raise RuntimeError(
            "Colocate vLLM rollouts require the optional 'vllm' dependency."
        ) from exc

    generation_kwargs = _build_base_generation_kwargs(trainer, overrides)
    structured_outputs_regex = getattr(
        trainer.vllm_generation, "structured_outputs_regex", None
    )
    if structured_outputs_regex:
        generation_kwargs["structured_outputs"] = StructuredOutputsParams(
            regex=structured_outputs_regex
        )
    if logprobs:
        generation_kwargs["logprobs"] = 0

    return SamplingParams(**generation_kwargs)


def _build_server_generation_kwargs(
    trainer: Any,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _build_base_generation_kwargs(trainer, overrides)


def generate_rollout_completions(
    trainer: Any,
    prompts: list[Any],
    *,
    generation_overrides: dict[str, Any] | None = None,
    as_chat: bool | None = None,
) -> list[dict[str, Any]]:
    """Generate one rollout completion per prompt via a TRL trainer's vLLM backend."""

    if not prompts:
        return []
    if not getattr(trainer, "use_vllm", False):
        raise RuntimeError(
            "Custom rollouts require vLLM to call generate_rollout_completions."
        )

    vllm_mode = getattr(trainer, "vllm_mode", None)
    if vllm_mode == "server":
        return _generate_rollout_completions_server(
            trainer, prompts, generation_overrides, as_chat
        )
    if vllm_mode == "colocate":
        return _generate_rollout_completions_colocate(
            trainer, prompts, generation_overrides, as_chat
        )
    raise ValueError(
        f"vllm_mode must be 'server' or 'colocate', got {vllm_mode!r}"
    )


def _generate_rollout_completions_server(
    trainer: Any,
    prompts: list[Any],
    generation_overrides: dict[str, Any] | None = None,
    as_chat: bool | None = None,
) -> list[dict[str, Any]]:
    generation_kwargs = _build_server_generation_kwargs(trainer, generation_overrides)

    if as_chat is None:
        as_chat = _is_chat_prompt(prompts[0])

    with _profiling_context(trainer, "vLLM.generate_rollout_server"):
        if as_chat:
            output = trainer.vllm_generation.vllm_client.chat(
                messages=prompts,
                **generation_kwargs,
                chat_template_kwargs=getattr(trainer, "chat_template_kwargs", None),
                tools=getattr(trainer, "tools", None) or None,
                chat_template=getattr(trainer, "chat_template", None),
            )
        else:
            output = trainer.vllm_generation.vllm_client.generate(
                prompts=prompts,
                **generation_kwargs,
            )

    return [
        {
            "prompt_ids": output["prompt_ids"][index],
            "completion_ids": list(output["completion_ids"][index]),
            "logprobs": list(output["logprobs"][index]),
            "text": trainer.processing_class.decode(
                output["completion_ids"][index],
                skip_special_tokens=True,
            ),
        }
        for index in range(len(prompts))
    ]


def _generate_rollout_completions_colocate(
    trainer: Any,
    prompts: list[Any],
    generation_overrides: dict[str, Any] | None = None,
    as_chat: bool | None = None,
) -> list[dict[str, Any]]:
    sampling_params = _build_colocate_sampling_params(trainer, generation_overrides)
    prompts_for_generation = prompts
    original_size = len(prompts)
    tensor_parallel_size = getattr(trainer, "vllm_tensor_parallel_size", 1)

    if tensor_parallel_size > 1:
        import torch

        gathered_prompts = [None for _ in range(tensor_parallel_size)]
        torch.distributed.all_gather_object(
            gathered_prompts,
            prompts,
            group=trainer.vllm_generation.tp_group,
        )
        prompts_for_generation = [
            prompt
            for group_prompts in gathered_prompts
            for prompt in group_prompts
        ]

    if as_chat is None:
        as_chat = _is_chat_prompt(prompts_for_generation[0])

    if getattr(trainer.args, "vllm_enable_sleep_mode", False):
        trainer.vllm_generation.llm.wake_up(tags=["kv_cache"])
        trainer.vllm_generation.llm.collective_rpc("reload_weights")

    with _profiling_context(trainer, "vLLM.generate_rollout"):
        if as_chat:
            vllm_outputs = trainer.vllm_generation.llm.chat(
                prompts_for_generation,
                sampling_params=sampling_params,
                use_tqdm=False,
            )
        else:
            vllm_outputs = trainer.vllm_generation.llm.generate(
                prompts_for_generation,
                sampling_params=sampling_params,
                use_tqdm=False,
            )

    results: list[dict[str, Any]] = []
    for request in vllm_outputs:
        if not request.outputs:
            results.append(
                {
                    "prompt_ids": request.prompt_token_ids,
                    "completion_ids": [],
                    "logprobs": [],
                    "text": "",
                }
            )
            continue

        sequence = request.outputs[0]
        logprobs = [
            next(iter(token_logprob.values())).logprob
            for token_logprob in sequence.logprobs
        ]
        results.append(
            {
                "prompt_ids": request.prompt_token_ids,
                "completion_ids": sequence.token_ids,
                "logprobs": logprobs,
                "text": sequence.text,
            }
        )

    if tensor_parallel_size > 1:
        import torch

        local_rank_in_group = torch.distributed.get_rank(
            group=trainer.vllm_generation.tp_group
        )
        tp_slice = slice(
            local_rank_in_group * original_size,
            (local_rank_in_group + 1) * original_size,
        )
        results = results[tp_slice]

    if getattr(trainer.args, "vllm_enable_sleep_mode", False):
        trainer.vllm_generation.llm.sleep(level=2)

    return results


__all__ = ["generate_rollout_completions"]
