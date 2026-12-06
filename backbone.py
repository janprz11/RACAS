# -*- coding: ascii -*-

from __future__ import annotations

import abc
import base64
from copy import copy, deepcopy
from io import BytesIO
import logging
import os
import re
import threading
from typing import Any
import weakref

# heavy dependencies imported lazily; lightweight backends (MockLLM,
# MockVLM) work without GPU libraries installed
openai = None  # type: Any  # loaded by _ensure_openai()
torch = None  # type: Any   # loaded by _ensure_torch()
transformers = None  # type: Any  # loaded by _ensure_transformers()
Image = None  # type: Any   # loaded by _ensure_pil()


def _ensure_openai() -> Any:
    global openai
    if openai is None:
        import openai as _openai
        openai = _openai
    return openai


def _ensure_torch() -> Any:
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


def _ensure_transformers() -> Any:
    global transformers
    if transformers is None:
        import transformers as _transformers
        transformers = _transformers
    return transformers


def _ensure_pil() -> Any:
    global Image
    if Image is None:
        from PIL import Image as _Image
        Image = _Image
    return Image

__all__ = [
    "Llama1B",
    "Llama3B",
    "Llama11B",
    "Llama11B_FP8",
    "ChatGPT41",
    "ChatGPT41Mini",
    "ChatGPT55",
    "ChatGPT56Sol",
    "MockLLM",
    "MockVLM",
    "OllamaQwen27B",
    "Qwen27B",
    "TensorRTQwen27B",
]

_pipeline_locks: dict[int, threading.Lock] = dict()
_reference_counter: dict[int, int] = dict()
_registry_refs: dict[int, weakref.ref] = dict()

HF_TOKEN = os.environ.get("HF_API_TOKEN", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")


def _register_shared_object(obj: Any) -> tuple[int, threading.Lock]:
    # register obj in the shared lock/refcount registry; a stale entry left
    # by a garbage-collected object whose id() was reused is reset first
    key = id(obj)
    ref = _registry_refs.get(key)
    if ref is not None and ref() is not obj:
        _pipeline_locks.pop(key, None)
        _reference_counter.pop(key, None)
    if key not in _pipeline_locks:
        _pipeline_locks[key] = threading.Lock()
        _reference_counter[key] = 0
    try:
        _registry_refs[key] = weakref.ref(obj)
    except TypeError:
        pass  # not all objects support weak references
    _reference_counter[key] += 1
    return key, _pipeline_locks[key]


def _unregister_shared_object(key: int) -> bool:
    # decrement the refcount; True when the last reference is gone;
    # defensive -- may run at interpreter shutdown with globals torn down
    try:
        _reference_counter[key] -= 1
        if _reference_counter[key] > 0:
            return False
        del _pipeline_locks[key]
        del _reference_counter[key]
        _registry_refs.pop(key, None)
        return True
    except Exception:
        return False


# alphabetical ordering within each inheritance level


class AbstractLargeModel(abc.ABC):

    @abc.abstractmethod
    def __init__(
        self, system_prompt: str | None = None, use_history: bool = True, **kwargs: Any
    ) -> None:
        pass

    # human-readable label for logging (e.g. "controller", "monitor:cam0")
    _tag: str = ""

    def set_decoding_params(self, params: dict[str, Any] | None) -> None:
        # M5: store explicit decoding parameters (temperature, top_p, seed)
        self._decoding_params = dict(params) if params else dict()

    @property
    @abc.abstractmethod
    def MODEL_ID(self) -> str:
        pass

    @abc.abstractmethod
    def clone(self) -> "AbstractLargeModel":
        pass

    @abc.abstractmethod
    def reset(self, system_prompt: str | None, use_history: bool) -> None:
        pass


class AbstractLLM(AbstractLargeModel):

    @abc.abstractmethod
    def __call__(self, prompt: str, max_new_tokens: int = 256) -> str:
        pass


class AbstractVLM(AbstractLargeModel):

    @abc.abstractmethod
    def __call__(
        self,
        prompt: str,
        image: Image.Image | None = None,
        max_new_tokens: int = 256,
    ) -> str:
        pass


class AbstractLocalLLM(AbstractLLM):

    def __init__(
        self,
        system_prompt: str | None = None,
        use_history: bool = True,
        device: Any = None,
        pipeline: transformers.Pipeline | None = None,
    ) -> None:
        _ensure_torch()
        _ensure_transformers()
        # select the device
        if device is None and pipeline is not None:
            self._device = pipeline.device
        elif device is None and torch.cuda.device_count() == 0:
            self._device = torch.device("cpu")
        elif device is None:
            self._device = max(
                range(torch.cuda.device_count()),
                key=lambda i: torch.cuda.get_device_properties(i).total_memory,
            )
        else:
            self._device = device
        if isinstance(self._device, int):
            self._device = torch.device(f"cuda:{self._device}")

        # setup the pipeline
        if pipeline is not None:
            self._pipeline = pipeline
        else:
            self._pipeline = self._make_pipeline()

        # setup lock and reference counter
        self._pipeline_id, self._lock = _register_shared_object(self._pipeline)

        self.reset(system_prompt, use_history)

    def __call__(self, prompt: str, max_new_tokens: int = 256) -> str:
        # build payload from history and append user prompt
        if hasattr(self, "history"):
            payload = self.history
        else:
            payload = copy(self._history)
        payload.append({"role": "user", "content": prompt})

        with self._lock:
            response = self._send_payload(payload, max_new_tokens=max_new_tokens)

        payload.append({"role": "assistant", "content": response})
        return response

    def __del__(self) -> None:
        # decrement reference count and free GPU memory if last reference;
        # guarded because __del__ may run during interpreter shutdown
        try:
            with self._lock:
                to_delete = _unregister_shared_object(self._pipeline_id)
            if to_delete:
                self._pipeline.model.to("cpu")
                del self._pipeline
                torch.cuda.empty_cache()
        except Exception:
            pass

    @abc.abstractmethod
    def _make_pipeline(self) -> transformers.Pipeline:
        pass

    @abc.abstractmethod
    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256
    ) -> str:
        pass

    def clone(self) -> "AbstractLocalLLM":
        # create a new instance sharing the same pipeline, then copy history
        rv = type(self)(
            system_prompt=self._system_prompt,
            use_history=self._use_history,
            pipeline=self._pipeline,
        )

        if hasattr(self, "history"):
            assert not hasattr(rv, "_history")
            rv.history = deepcopy(self.history)
        else:
            assert not hasattr(rv, "history")
            rv._history = deepcopy(self._history)

        # M5: propagate decoding parameters to clones
        if hasattr(self, "_decoding_params"):
            rv._decoding_params = dict(self._decoding_params)

        return rv

    def reset(self, system_prompt: str | None, use_history: bool) -> None:
        # set up history list and toggle between mutable and immutable modes
        history = list()
        self._system_prompt = system_prompt
        if self._system_prompt is not None:
            history.append({"role": "system", "content": self._system_prompt})
        self._use_history = use_history

        if self._use_history:
            self.history = history
            if hasattr(self, "_history"):
                del self._history
        else:
            self._history = history
            if hasattr(self, "history"):
                del self.history


class AbstractLocalVLM(AbstractVLM):

    def __init__(
        self,
        system_prompt: str | None = None,
        use_history: bool = True,
        device: Any = None,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        _ensure_torch()
        _ensure_transformers()
        # select the device
        if device is None and model is not None:
            self._device = model.device
        elif device is None and torch.cuda.device_count() == 0:
            self._device = torch.device("cpu")
        elif device is None:
            self._device = max(
                range(torch.cuda.device_count()),
                key=lambda i: torch.cuda.get_device_properties(i).total_memory,
            )
        else:
            self._device = device
        if isinstance(self._device, int):
            self._device = torch.device(f"cuda:{self._device}")

        # setup the model and processor
        if model is not None:
            assert processor is not None
            self._model = model
            self._processor = processor
        else:
            assert processor is None
            self._model = self._make_model()
            self._processor = self._make_processor()

        # setup lock and reference counter
        self._pipeline_id, self._lock = _register_shared_object(self._model)

        self.reset(system_prompt, use_history)

    def __call__(
        self,
        prompt: str,
        image: Image.Image | None = None,
        max_new_tokens: int = 256,
        prefill: bool = False,
    ) -> str:
        # build multimodal payload with optional image and text
        if hasattr(self, "history"):
            payload = self.history
        else:
            payload = copy(self._history)
        payload.append({"role": "user", "content": list()})
        if image is not None:
            payload[-1]["content"].append({"type": "image", "image": image})
        payload[-1]["content"].append({"type": "text", "text": prompt})

        with self._lock:
            response = self._send_payload(
                payload, max_new_tokens=max_new_tokens, prefill=prefill,
            )

        payload.append(
            {"role": "assistant", "content": [{"type": "text", "text": response}]}
        )
        return response

    def __del__(self) -> None:
        # decrement reference count and free GPU memory if last reference;
        # guarded because __del__ may run during interpreter shutdown
        try:
            with self._lock:
                to_delete = _unregister_shared_object(self._pipeline_id)
            if to_delete:
                self._model.to("cpu")
                del self._model
                del self._processor
                torch.cuda.empty_cache()
        except Exception:
            pass

    @abc.abstractmethod
    def _make_model(self) -> Any:
        pass

    @abc.abstractmethod
    def _make_processor(self) -> Any:
        pass

    @abc.abstractmethod
    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256
    ) -> str:
        pass

    def _forward_logits(
        self,
        payload: list[dict[str, Any]],
        continuation: str,
    ) -> Any:
        # R3: forward pass returning logits at the last token position
        raise NotImplementedError(
            f"{type(self).__name__} does not support logit extraction"
        )

    def _forward_hidden_states(
        self,
        payload: list[dict[str, Any]],
        continuation: str,
        layers: list[int],
        dtype: str = "float16",
    ) -> dict[str, Any]:
        # R4: forward pass capturing hidden states at specified layers
        raise NotImplementedError(
            f"{type(self).__name__} does not support hidden-state capture"
        )

    def _send_payload_batch(
        self,
        payloads: list[list[dict[str, Any]]],
        max_new_tokens: int = 256,
        prefill: bool = False,
        return_token_counts: bool = False,
    ) -> list:
        # R11a: sequential batch API; loops over payloads one at a time
        results = []
        for payload in payloads:
            with self._lock:
                r = self._send_payload(
                    payload,
                    max_new_tokens=max_new_tokens,
                    prefill=prefill,
                    return_token_counts=return_token_counts,
                )
            results.append(r)
        return results

    def clone(self) -> "AbstractLocalVLM":
        rv = type(self)(
            system_prompt=self._system_prompt,
            use_history=self._use_history,
            model=self._model,
            processor=self._processor,
        )

        if hasattr(self, "history"):
            assert not hasattr(rv, "_history")
            rv.history = deepcopy(self.history)
        else:
            assert not hasattr(rv, "history")
            rv._history = deepcopy(self._history)

        # M5: propagate decoding parameters to clones
        if hasattr(self, "_decoding_params"):
            rv._decoding_params = dict(self._decoding_params)

        return rv

    def reset(self, system_prompt: str | None, use_history: bool) -> None:
        history = list()
        self._system_prompt = system_prompt
        if self._system_prompt is not None:
            history.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self._system_prompt}],
                }
            )
        self._use_history = use_history

        if self._use_history:
            self.history = history
            if hasattr(self, "_history"):
                del self._history
        else:
            self._history = history
            if hasattr(self, "history"):
                del self.history


class AbstractRemoteLLM(AbstractLLM):

    def __init__(
        self,
        system_prompt: str | None = None,
        use_history: bool = True,
        client: Any = None,
    ) -> None:
        _ensure_openai()
        # set up API client and register lock and reference counter
        if client is not None:
            self._client = client
        else:
            self._client = self._make_client()

        self._pipeline_id, self._lock = _register_shared_object(self._client)

        self.reset(system_prompt, use_history)

    def __call__(self, prompt: str, max_new_tokens: int = 256) -> str:
        if hasattr(self, "history"):
            payload = self.history
        else:
            payload = copy(self._history)
        payload.append({"role": "user", "content": prompt})

        # remote API clients are thread-safe and IO-bound; serializing calls
        # here would defeat concurrent monitor queries
        response = self._send_payload(payload, max_new_tokens=max_new_tokens)

        payload.append({"role": "assistant", "content": response})
        return response

    def __del__(self) -> None:
        # guarded because __del__ may run during interpreter shutdown
        try:
            with self._lock:
                to_delete = _unregister_shared_object(self._pipeline_id)
            if to_delete:
                del self._client
        except Exception:
            pass

    @abc.abstractmethod
    def _make_client(self) -> Any:
        pass

    @abc.abstractmethod
    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256
    ) -> str:
        pass

    def clone(self) -> "AbstractRemoteLLM":
        rv = type(self)(
            system_prompt=self._system_prompt,
            use_history=self._use_history,
            client=self._client,
        )

        if hasattr(self, "history"):
            assert not hasattr(rv, "_history")
            rv.history = deepcopy(self.history)
        else:
            assert not hasattr(rv, "history")
            rv._history = deepcopy(self._history)

        # M5: propagate decoding parameters to clones
        if hasattr(self, "_decoding_params"):
            rv._decoding_params = dict(self._decoding_params)

        return rv

    def reset(self, system_prompt: str | None, use_history: bool) -> None:
        history = list()
        self._system_prompt = system_prompt
        if self._system_prompt is not None:
            history.append({"role": "system", "content": self._system_prompt})
        self._use_history = use_history

        if self._use_history:
            self.history = history
            if hasattr(self, "_history"):
                del self._history
        else:
            self._history = history
            if hasattr(self, "history"):
                del self.history


class AbstractRemoteVLM(AbstractVLM):

    def __init__(
        self,
        system_prompt: str | None = None,
        use_history: bool = True,
        client: Any = None,
    ) -> None:
        _ensure_openai()
        _ensure_pil()
        if client is not None:
            self._client = client
        else:
            self._client = self._make_client()

        self._pipeline_id, self._lock = _register_shared_object(self._client)

        self.reset(system_prompt, use_history)

    def __call__(
        self,
        prompt: str,
        image: Image.Image | None = None,
        max_new_tokens: int = 256,
    ) -> str:
        # build multimodal payload with optional image and text
        if hasattr(self, "history"):
            payload = self.history
        else:
            payload = copy(self._history)
        payload.append({"role": "user", "content": list()})
        if image is not None:
            payload[-1]["content"].append({"type": "image", "image": image})
        payload[-1]["content"].append({"type": "text", "text": prompt})

        # remote API clients are thread-safe and IO-bound; serializing calls
        # here would defeat concurrent monitor queries
        response = self._send_payload(payload, max_new_tokens=max_new_tokens)

        payload.append(
            {"role": "assistant", "content": [{"type": "text", "text": response}]}
        )
        return response

    def __del__(self) -> None:
        # guarded because __del__ may run during interpreter shutdown
        try:
            with self._lock:
                to_delete = _unregister_shared_object(self._pipeline_id)
            if to_delete:
                del self._client
        except Exception:
            pass

    @abc.abstractmethod
    def _make_client(self) -> Any:
        pass

    @abc.abstractmethod
    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256
    ) -> str:
        pass

    def clone(self) -> "AbstractRemoteVLM":
        rv = type(self)(
            system_prompt=self._system_prompt,
            use_history=self._use_history,
            client=self._client,
        )

        if hasattr(self, "history"):
            assert not hasattr(rv, "_history")
            rv.history = deepcopy(self.history)
        else:
            assert not hasattr(rv, "history")
            rv._history = deepcopy(self._history)

        # M5: propagate decoding parameters to clones
        if hasattr(self, "_decoding_params"):
            rv._decoding_params = dict(self._decoding_params)

        return rv

    def reset(self, system_prompt: str | None, use_history: bool) -> None:
        history = list()
        self._system_prompt = system_prompt
        if self._system_prompt is not None:
            history.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self._system_prompt}],
                }
            )
        self._use_history = use_history

        if self._use_history:
            self.history = history
            if hasattr(self, "_history"):
                del self._history
        else:
            self._history = history
            if hasattr(self, "history"):
                del self.history


class AbstractChatGPT(AbstractRemoteVLM):

    def _make_client(self) -> openai.OpenAI:
        # the SDK retries 429/5xx/timeouts with exponential backoff
        return openai.OpenAI(api_key=OPENAI_API_KEY, timeout=120.0, max_retries=5)

    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256
    ) -> str:
        # reformat the payload to match the OpenAI API
        messages = list()
        for message in payload:
            if message["role"] == "system":
                messages.append(
                    {"role": "system", "content": message["content"][0]["text"]}
                )
            elif message["role"] == "user":
                content = list()
                for item in message["content"]:
                    if item["type"] == "text":
                        content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "image":
                        # encode PIL image to base64 PNG for the OpenAI API
                        try:
                            buffered = BytesIO()
                            item["image"].save(buffered, format="PNG")
                            encoded_image = base64.b64encode(
                                buffered.getvalue()
                            ).decode("utf-8")
                            content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{encoded_image}"
                                    },
                                }
                            )
                        except OSError as e:
                            logging.warning(
                                f"Failed to process image: {e}. Skipping image."
                            )
                            content.append(
                                {
                                    "type": "text",
                                    "text": "[Image processing failed - corrupted or truncated image]",
                                }
                            )
                messages.append({"role": "user", "content": content})
            elif message["role"] == "assistant":
                messages.append(
                    {"role": "assistant", "content": message["content"][0]["text"]}
                )

        # M5: build the API kwargs, injecting explicit decoding parameters
        api_kwargs: dict[str, Any] = dict(
            model=self.MODEL_ID.split("/")[1],
            messages=messages,
            max_completion_tokens=max_new_tokens,
        )
        decoding = getattr(self, "_decoding_params", {})
        if decoding.get("temperature") is not None:
            api_kwargs["temperature"] = decoding["temperature"]
        if decoding.get("top_p") is not None:
            api_kwargs["top_p"] = decoding["top_p"]
        if decoding.get("seed") is not None:
            api_kwargs["seed"] = decoding["seed"]

        # send formatted messages to the OpenAI completions endpoint
        response = self._client.chat.completions.create(**api_kwargs)
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError(
                "OpenAI returned no content "
                f"(finish_reason={response.choices[0].finish_reason})"
            )
        return content


class AbstractLlamaLLM(AbstractLocalLLM):

    def _make_pipeline(self) -> transformers.Pipeline:
        return transformers.pipeline(
            "text-generation",
            device=self._device,
            model=self.MODEL_ID,
            token=HF_TOKEN,
            torch_dtype=torch.bfloat16,
        )

    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        # M5: pass explicit decoding parameters to the pipeline
        gen_kwargs: dict[str, Any] = dict(max_new_tokens=max_new_tokens)
        decoding = getattr(self, "_decoding_params", {})
        if decoding.get("temperature") is not None:
            gen_kwargs["temperature"] = decoding["temperature"]
        if decoding.get("top_p") is not None:
            gen_kwargs["top_p"] = decoding["top_p"]
        outputs = self._pipeline(payload, **gen_kwargs)
        return outputs[0]["generated_text"][-1]["content"]


class AbstractLlamaVLM(AbstractLocalVLM):

    def _make_model(self) -> transformers.MllamaForConditionalGeneration:
        return transformers.MllamaForConditionalGeneration.from_pretrained(
            self.MODEL_ID,
            token=HF_TOKEN,
            torch_dtype=torch.bfloat16,
        ).to(device=self._device)

    def _make_processor(self) -> transformers.AutoProcessor:
        return transformers.AutoProcessor.from_pretrained(self.MODEL_ID, token=HF_TOKEN)

    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        # get all the images from the payload
        images = list()
        for message in payload:
            for item in message["content"]:
                if item["type"] == "image":
                    images.append(item["image"])

        # prepare the input
        input_text = self._processor.apply_chat_template(
            payload, add_generation_prompt=True
        )
        inputs = self._processor(
            images if len(images) > 0 else None,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self._device)

        # M5: pass explicit decoding parameters to model.generate
        gen_kwargs: dict[str, Any] = dict(max_new_tokens=max_new_tokens)
        decoding = getattr(self, "_decoding_params", {})
        if decoding.get("temperature") is not None:
            gen_kwargs["temperature"] = decoding["temperature"]
            if decoding["temperature"] > 0:
                gen_kwargs["do_sample"] = True
        if decoding.get("top_p") is not None:
            gen_kwargs["top_p"] = decoding["top_p"]
            gen_kwargs["do_sample"] = True

        # generate the output and return it
        output = self._model.generate(**inputs, **gen_kwargs)
        response = self._processor.decode(output[0])
        return response.split("<|end_header_id|>")[-1].removesuffix("<|eot_id|>")


class ChatGPT41(AbstractChatGPT):

    @property
    def MODEL_ID(self) -> str:
        return "OpenAI/gpt-4.1"


class ChatGPT41Mini(AbstractChatGPT):

    @property
    def MODEL_ID(self) -> str:
        return "OpenAI/gpt-4.1-mini"


class ChatGPT55(AbstractChatGPT):

    @property
    def MODEL_ID(self) -> str:
        return "OpenAI/gpt-5.5"


class ChatGPT56Sol(AbstractChatGPT):

    @property
    def MODEL_ID(self) -> str:
        return "OpenAI/gpt-5.6-sol"


class Llama1B(AbstractLlamaLLM):

    @property
    def MODEL_ID(self) -> str:
        return "meta-llama/Llama-3.2-1B-Instruct"


class Llama3B(AbstractLlamaLLM):

    @property
    def MODEL_ID(self) -> str:
        return "meta-llama/Llama-3.2-3B-Instruct"


class Llama11B(AbstractLlamaVLM):

    @property
    def MODEL_ID(self) -> str:
        return "meta-llama/Llama-3.2-11B-Vision-Instruct"


class Llama11B_FP8(AbstractLlamaVLM):

    def _make_model(self) -> transformers.AutoModelForCausalLM:
        return transformers.AutoModelForCausalLM.from_pretrained(
            self.MODEL_ID,
            low_cpu_mem_usage=True,
            token=HF_TOKEN,
            trust_remote_code=True,
            torch_dtype="auto",
        ).to(device=self._device)

    @property
    def MODEL_ID(self) -> str:
        return "RedHatAI/Llama-3.2-11B-Vision-Instruct-FP8-dynamic"


# ---------------------------------------------------------------------------
# R2: Qwen3.6 multimodal backend -- direct HuggingFace load
# ---------------------------------------------------------------------------


class AbstractQwenVLM(AbstractLocalVLM):
    # local Qwen3.6 VLM via HuggingFace; native thinking disabled

    def _make_model(self) -> Any:
        return transformers.AutoModelForMultimodalLM.from_pretrained(
            self.MODEL_ID,
            token=HF_TOKEN,
            dtype=torch.bfloat16,
            device_map="auto",
        )

    def _make_processor(self) -> Any:
        return transformers.AutoProcessor.from_pretrained(
            self.MODEL_ID, token=HF_TOKEN,
        )

    # prefill string injected at the start of every assistant turn; the
    # unfinished sentence prevents the model from closing the tag early
    _ASSISTANT_PREFILL = "<think>\nAnalysing the situation step by step:\n"

    def _send_payload(
        self,
        payload: list[dict[str, Any]],
        max_new_tokens: int = 256,
        prefill: bool = False,
        return_token_counts: bool = False,
    ) -> str | tuple[str, int, int]:
        if prefill:
            # append a partial assistant message to force structured
            # reasoning inside <think> tags
            effective = list(payload) + [
                {"role": "assistant", "content": self._ASSISTANT_PREFILL},
            ]
            template_kwargs = dict(
                add_generation_prompt=False,
                continue_final_message=True,
            )
        else:
            effective = payload
            template_kwargs = dict(add_generation_prompt=True)

        inputs = self._processor.apply_chat_template(
            effective,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            **template_kwargs,
        ).to(self._model.device)

        prompt_tokens = inputs["input_ids"].shape[-1]

        # M5: pass explicit decoding parameters to model.generate
        gen_kwargs: dict[str, Any] = dict(max_new_tokens=max_new_tokens)
        decoding = getattr(self, "_decoding_params", {})
        if decoding.get("temperature") is not None:
            gen_kwargs["temperature"] = decoding["temperature"]
            if decoding["temperature"] > 0:
                gen_kwargs["do_sample"] = True
        if decoding.get("top_p") is not None:
            gen_kwargs["top_p"] = decoding["top_p"]
            gen_kwargs["do_sample"] = True

        # generate and decode only the new tokens
        output = self._model.generate(**inputs, **gen_kwargs)
        generated_ids = output[0][prompt_tokens:]
        completion_tokens = len(generated_ids)
        decoded = self._processor.decode(generated_ids, skip_special_tokens=True)
        if prefill:
            decoded = self._ASSISTANT_PREFILL + decoded
        if return_token_counts:
            return decoded, prompt_tokens, completion_tokens
        return decoded

    def _forward_logits(
        self,
        payload: list[dict[str, Any]],
        continuation: str,
    ) -> Any:
        # R3: forward pass returning logits at the last continuation token
        _ensure_torch()

        # build the base prompt via the chat template then tokenise the
        # continuation separately; avoids enable_thinking=False modifying
        # <think>/<result> tags inside the continuation
        base_inputs = self._processor.apply_chat_template(
            list(payload),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            add_generation_prompt=True,
        )
        base_ids = base_inputs["input_ids"][0]  # 1-D tensor

        # tokenise the continuation as raw text (no special tokens)
        cont_ids = self._processor.tokenizer.encode(
            continuation, add_special_tokens=False, return_tensors="pt",
        )[0]  # 1-D tensor

        # concatenate and build inputs
        input_ids = torch.cat([base_ids, cont_ids]).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model.forward(**inputs)

        # logits shape: (1, seq_len, vocab_size) -- take last position
        return outputs.logits[0, -1, :].detach().float().cpu()

    def _forward_hidden_states(
        self,
        payload: list[dict[str, Any]],
        continuation: str,
        layers: list[int],
        dtype: str = "float16",
    ) -> dict[str, Any]:
        # R4: capture residual-stream activations at the decision token
        _ensure_torch()
        import numpy as np

        # build inputs (same as _forward_logits)
        base_inputs = self._processor.apply_chat_template(
            list(payload),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            add_generation_prompt=True,
        )
        base_ids = base_inputs["input_ids"][0]
        cont_ids = self._processor.tokenizer.encode(
            continuation, add_special_tokens=False, return_tensors="pt",
        )[0]
        input_ids = torch.cat([base_ids, cont_ids]).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        # register hooks on the requested layers
        captured: dict[int, Any] = {}
        handles = []

        # get the transformer layers (model-specific path)
        model_layers = None
        if hasattr(self._model, "model") and hasattr(self._model.model, "layers"):
            model_layers = self._model.model.layers
        elif hasattr(self._model, "transformer") and hasattr(self._model.transformer, "h"):
            model_layers = self._model.transformer.h

        if model_layers is None:
            raise RuntimeError(
                "Cannot locate transformer layers for hidden-state capture"
            )

        for layer_idx in layers:
            if layer_idx >= len(model_layers):
                raise ValueError(
                    f"Layer {layer_idx} out of range "
                    f"(model has {len(model_layers)} layers)"
                )

            def _make_hook(idx: int):
                def hook(module, input, output):
                    # output is typically a tuple; first element is the
                    # hidden state tensor of shape (batch, seq_len, hidden_dim)
                    if isinstance(output, tuple):
                        hs = output[0]
                    else:
                        hs = output
                    # capture the last token's hidden state
                    captured[idx] = hs[0, -1, :].detach().cpu()
                return hook

            h = model_layers[layer_idx].register_forward_hook(
                _make_hook(layer_idx)
            )
            handles.append(h)

        try:
            with torch.no_grad():
                self._model.forward(**inputs)
        finally:
            for h in handles:
                h.remove()

        # convert to numpy with the requested dtype
        np_dtype = np.float16 if dtype == "float16" else np.float32
        activations = {}
        for layer_idx, tensor in captured.items():
            activations[layer_idx] = tensor.numpy().astype(np_dtype)

        return {
            "layers": layers,
            "dtype": dtype,
            "model_revision": getattr(self, "MODEL_ID", "unknown"),
            "activations": activations,
        }


class Qwen27B(AbstractQwenVLM):

    @property
    def MODEL_ID(self) -> str:
        return "Qwen/Qwen3.6-27B"


# ---------------------------------------------------------------------------
# Ollama backend -- quantised models served via ollama's native HTTP API
# ---------------------------------------------------------------------------


class OllamaQwen27B(AbstractRemoteVLM):
    # Qwen 3.6-27B via local ollama (q8_0); thinking disabled

    OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

    @property
    def MODEL_ID(self) -> str:
        return "qwen3.6:27b-q8_0"

    def __call__(
        self,
        prompt: str,
        image: "Image.Image | None" = None,
        max_new_tokens: int = 256,
        prefill: bool = False,
        **kwargs: Any,
    ) -> str:
        # prefill accepted for call-site compatibility with local VLM
        # backends but ignored; ollama thinking controlled via the
        # ``think`` field in the request body
        return super().__call__(prompt, image=image, max_new_tokens=max_new_tokens)

    def _make_client(self) -> str:
        # return the base URL; no external client library needed
        return self.OLLAMA_URL

    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256
    ) -> str:
        import json
        import urllib.request

        # convert internal payload to ollama's native message format
        messages = list()
        for message in payload:
            if message["role"] == "system":
                messages.append(
                    {"role": "system", "content": message["content"][0]["text"]}
                )
            elif message["role"] == "user":
                text_parts = list()
                images = list()
                for item in message["content"]:
                    if item["type"] == "text":
                        text_parts.append(item["text"])
                    elif item["type"] == "image":
                        try:
                            buffered = BytesIO()
                            item["image"].save(buffered, format="PNG")
                            images.append(
                                base64.b64encode(buffered.getvalue()).decode("utf-8")
                            )
                        except OSError as e:
                            logging.warning(
                                f"Failed to process image: {e}. Skipping image."
                            )
                msg: dict[str, Any] = {
                    "role": "user",
                    "content": " ".join(text_parts),
                }
                if images:
                    msg["images"] = images
                messages.append(msg)
            elif message["role"] == "assistant":
                messages.append(
                    {"role": "assistant", "content": message["content"][0]["text"]}
                )

        body: dict[str, Any] = {
            "model": self.MODEL_ID,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"num_predict": max_new_tokens},
        }
        decoding = getattr(self, "_decoding_params", {})
        if decoding.get("temperature") is not None:
            body["options"]["temperature"] = decoding["temperature"]
        if decoding.get("top_p") is not None:
            body["options"]["top_p"] = decoding["top_p"]
        if decoding.get("seed") is not None:
            body["options"]["seed"] = decoding["seed"]

        url = f"{self._client}/api/chat"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=300)
        data = json.loads(resp.read())

        content = data.get("message", {}).get("content")
        if not content:
            raise RuntimeError(f"Ollama returned no content: {data}")
        return content


# ---------------------------------------------------------------------------
# TensorRT Edge-LLM backend -- NVIDIA optimised inference via OpenAI API
# ---------------------------------------------------------------------------


class TensorRTQwen27B(AbstractRemoteVLM):
    # Qwen 3.6-27B via TensorRT Edge-LLM; NVFP4 quantisation

    TENSORRT_URL = os.environ.get("TENSORRT_URL", "http://localhost:8000")
    TENSORRT_MODEL = os.environ.get(
        "TENSORRT_MODEL", "nvidia/Qwen3.6-27B-NVFP4"
    )
    # MTP speculative decoding; set to a positive integer to enable
    # (e.g. "3" for 3 speculative tokens); "" or "0" to disable
    TENSORRT_MTP_TOKENS = os.environ.get("TENSORRT_MTP_TOKENS", "3")
    # engine limits; the default --max-input-len (4096) is too small once
    # the system prompt includes action history and base64-encoded images
    TENSORRT_MAX_INPUT_LEN = os.environ.get("TENSORRT_MAX_INPUT_LEN", "32768")
    TENSORRT_MAX_KV_CACHE = os.environ.get("TENSORRT_MAX_KV_CACHE", "65536")

    # class-level server process; shared across all instances / clones
    _server_proc: "subprocess.Popen[bytes] | None" = None
    _model_id: str | None = None

    @classmethod
    def _server_is_alive(cls) -> bool:
        # check if the server is responding on its health endpoint
        import urllib.request

        try:
            urllib.request.urlopen(
                f"{cls.TENSORRT_URL}/v1/models", timeout=3
            )
            return True
        except Exception:
            return False

    @classmethod
    def _start_server(cls) -> None:
        # spawn tensorrt-edgellm-serve and block until it is ready
        import atexit
        import shutil
        import subprocess
        import time

        exe = shutil.which("tensorrt-edgellm-serve")
        if exe is None:
            raise RuntimeError(
                "tensorrt-edgellm-serve not found. "
                "Install with: pip install 'tensorrt-edgellm[server]'"
            )

        # parse port from URL
        from urllib.parse import urlparse

        port = str(urlparse(cls.TENSORRT_URL).port or 8000)

        cmd = [
            exe,
            cls.TENSORRT_MODEL,
            "--port", port,
            "--log-level", "info",
        ]
        # engine limits; clear cache so a change in max-input-len or
        # max-kv-cache-capacity triggers a rebuild instead of silently
        # reusing a stale engine compiled with smaller limits
        cmd += [
            "--clear-engine-cache",
            "--max-input-len", cls.TENSORRT_MAX_INPUT_LEN,
            "--max-kv-cache-capacity", cls.TENSORRT_MAX_KV_CACHE,
        ]
        # MTP speculative decoding; ~3x speedup on NVFP4
        mtp = cls.TENSORRT_MTP_TOKENS.strip()
        if mtp and mtp != "0":
            cmd += [
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":' + mtp + '}',
            ]
        logging.info("Starting TensorRT Edge-LLM server: %s", " ".join(cmd))
        cls._server_proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        atexit.register(cls._stop_server)

        # wait for the server to become ready; engine build can be slow
        # on first launch
        deadline = time.monotonic() + 600  # 10-minute timeout
        while time.monotonic() < deadline:
            if cls._server_proc.poll() is not None:
                # process exited; read whatever output it produced
                out = cls._server_proc.stdout.read().decode(errors="replace")
                raise RuntimeError(
                    f"TensorRT Edge-LLM server exited with code "
                    f"{cls._server_proc.returncode}:\n{out[-2000:]}"
                )
            if cls._server_is_alive():
                logging.info("TensorRT Edge-LLM server is ready.")
                return
            time.sleep(2)

        cls._stop_server()
        raise RuntimeError(
            "TensorRT Edge-LLM server did not become ready within 10 minutes."
        )

    @classmethod
    def _stop_server(cls) -> None:
        # terminate the managed server process if we started it
        if cls._server_proc is not None and cls._server_proc.poll() is None:
            logging.info("Stopping TensorRT Edge-LLM server (pid %d).",
                         cls._server_proc.pid)
            cls._server_proc.terminate()
            try:
                cls._server_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                cls._server_proc.kill()
            cls._server_proc = None

    @property
    def MODEL_ID(self) -> str:
        if self._model_id is None:
            import json
            import urllib.request

            try:
                url = f"{self.TENSORRT_URL}/v1/models"
                resp = urllib.request.urlopen(url, timeout=5)
                data = json.loads(resp.read())
                self._model_id = data["data"][0]["id"]
            except Exception:
                self._model_id = self.TENSORRT_MODEL
        return self._model_id

    # R3: lazy-loaded tokenizer / processor (no model weights)
    @property
    def _processor(self) -> Any:
        if not hasattr(self, "_processor_cache"):
            from transformers import AutoProcessor

            self._processor_cache = AutoProcessor.from_pretrained(
                self.TENSORRT_MODEL, trust_remote_code=True,
            )
        return self._processor_cache

    # -- R3: action-distribution readout via /v1/chat/completions -----------

    # when True, _send_payload requests logprobs from the server and
    # stores them in _last_logprobs_data for the R3 readout to consume
    _r3_logprobs_enabled: bool = False
    _r3_top_logprobs: int = 20
    _last_logprobs_data: dict[str, Any] | None = None

    def _readout_generate(
        self,
        payload: list[dict[str, Any]],
        max_new_tokens: int = 8192,
    ) -> tuple[str, dict[str, Any] | None]:
        # R3: generate a response with logprobs enabled for readout
        saved = self._r3_logprobs_enabled
        self._r3_logprobs_enabled = True
        try:
            response = self._send_payload(
                payload, max_new_tokens=max_new_tokens,
            )
        finally:
            self._r3_logprobs_enabled = saved
        return response, self._last_logprobs_data

    # regex to strip <think>...</think> blocks; Qwen 3.6 thinks by default
    _THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

    def __call__(
        self,
        prompt: str,
        image: "Image.Image | None" = None,
        max_new_tokens: int = 256,
        prefill: bool = False,
        **kwargs: Any,
    ) -> str:
        # prefill accepted for call-site compatibility with local VLM
        # backends but ignored; TensorRT Edge-LLM does not support
        # assistant prefill via the OpenAI-compatible API
        # cap max_new_tokens; the engine KV cache is shared between prompt
        # and completion so too many tokens causes a 500 error
        max_new_tokens = min(max_new_tokens, 4096)

        # build payload from history (same as AbstractRemoteVLM.__call__)
        if hasattr(self, "history"):
            payload = self.history
        else:
            payload = copy(self._history)
        payload.append({"role": "user", "content": list()})
        if image is not None:
            payload[-1]["content"].append({"type": "image", "image": image})
        payload[-1]["content"].append({"type": "text", "text": prompt})

        response = self._send_payload(payload, max_new_tokens=max_new_tokens)

        # strip <think> blocks from history so intermediate reasoning does
        # not pollute context; when prefill=False also strip from the
        # returned text; when prefill=True return the full text so
        # mindstorm._extract_thinking_content() can find the reasoning
        cleaned = self._THINK_RE.sub("", response).strip()
        payload.append(
            {"role": "assistant",
             "content": [{"type": "text", "text": cleaned}]}
        )
        return response if prefill else cleaned

    def _make_client(self) -> str:
        # return the base URL, starting the server first if needed
        if not self._server_is_alive():
            self._start_server()
        return self.TENSORRT_URL

    def _send_payload(
        self, payload: list[dict[str, Any]], max_new_tokens: int = 256
    ) -> str:
        import json
        import urllib.request

        # convert internal payload to OpenAI chat completions format
        # TensorRT Edge-LLM crashes with multiple system messages so
        # merge everything into a single system message
        messages: list[dict[str, Any]] = []
        system_parts: list[str] = []
        for message in payload:
            if message["role"] == "system":
                system_parts.append(message["content"][0]["text"])
            elif message["role"] == "user":
                content = list()
                for item in message["content"]:
                    if item["type"] == "text":
                        content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "image":
                        try:
                            buffered = BytesIO()
                            item["image"].save(buffered, format="PNG")
                            encoded_image = base64.b64encode(
                                buffered.getvalue()
                            ).decode("utf-8")
                            content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{encoded_image}"
                                    },
                                }
                            )
                        except OSError as e:
                            logging.warning(
                                f"Failed to process image: {e}. Skipping image."
                            )
                            content.append(
                                {
                                    "type": "text",
                                    "text": "[Image processing failed]",
                                }
                            )
                messages.append({"role": "user", "content": content})
            elif message["role"] == "assistant":
                messages.append(
                    {"role": "assistant", "content": message["content"][0]["text"]}
                )

        # emit the single merged system message at the front
        if system_parts:
            messages.insert(
                0, {"role": "system", "content": "\n".join(system_parts)}
            )

        # debug: log payload size per message and total
        _log = logging.getLogger(__name__)
        total_chars = 0
        for i, msg in enumerate(messages):
            if msg["role"] == "system":
                n = len(msg["content"])
            elif msg["role"] == "assistant":
                n = len(msg["content"])
            else:
                # user messages: sum text parts, count images
                n = 0
                imgs = 0
                for part in msg["content"]:
                    if part.get("type") == "text":
                        n += len(part["text"])
                    elif part.get("type") == "image_url":
                        imgs += 1
                if imgs:
                    _log.debug(
                        "payload[%d] role=%s chars=%d images=%d",
                        i, msg["role"], n, imgs,
                    )
            if msg["role"] != "user" or not any(
                p.get("type") == "image_url" for p in msg.get("content", [])
            ):
                _log.debug(
                    "payload[%d] role=%s chars=%d",
                    i, msg["role"], n,
                )
            total_chars += n
        _log.debug(
            "[%s] payload total: %d messages, %d chars, max_new_tokens=%d",
            self._tag or "unknown", len(messages), total_chars, max_new_tokens,
        )

        body: dict[str, Any] = {
            "model": self.MODEL_ID,
            "messages": messages,
            "max_completion_tokens": max_new_tokens,
        }
        decoding = getattr(self, "_decoding_params", {})
        if decoding.get("temperature") is not None:
            body["temperature"] = decoding["temperature"]
        if decoding.get("top_p") is not None:
            body["top_p"] = decoding["top_p"]
        if decoding.get("seed") is not None:
            body["seed"] = decoding["seed"]

        # R3: request per-token logprobs when enabled
        if self._r3_logprobs_enabled:
            body["logprobs"] = True
            body["top_logprobs"] = self._r3_top_logprobs

        url = f"{self._client}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=300)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            has_image = any(
                p.get("type") == "image_url"
                for m in messages if isinstance(m.get("content"), list)
                for p in m["content"]
            )
            _log.error(
                "[%s] TensorRT HTTP %d: %s | payload %d bytes, "
                "%d messages, has_image=%s",
                self._tag or "unknown", exc.code, err_body[:500],
                len(json.dumps(body).encode()), len(messages), has_image,
            )
            raise
        data = json.loads(resp.read())

        # R5: capture token usage for step-level logging
        self._last_usage = data.get("usage") or {}
        _log.debug(
            "[%s] response usage: prompt_tokens=%s completion_tokens=%s"
            " total=%s",
            self._tag or "unknown",
            self._last_usage.get("prompt_tokens"),
            self._last_usage.get("completion_tokens"),
            self._last_usage.get("total_tokens"),
        )

        # R3: capture logprobs for action-distribution readout
        choice = data.get("choices", [{}])[0]
        if self._r3_logprobs_enabled:
            self._last_logprobs_data = choice.get("logprobs")
        else:
            self._last_logprobs_data = None

        msg = choice.get("message", {})
        # some OpenAI-compatible servers split reasoning into a separate
        # field; recombine so the caller sees the full output
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        if reasoning:
            full = "<think>\n" + reasoning + "\n</think>\n" + content
        else:
            full = content
        if not full:
            raise RuntimeError(f"TensorRT Edge-LLM returned no content: {data}")
        return full


# ---------------------------------------------------------------------------
# R2: Mock backend -- scripted or cycling responses for tests
# ---------------------------------------------------------------------------


class MockLLM(AbstractLLM):
    # mock LLM returning scripted responses; cycles through them

    def __init__(
        self,
        system_prompt: str | None = None,
        use_history: bool = True,
        responses: list[str] | None = None,
    ) -> None:
        self._responses = list(responses or [
            "<think>ok</think>\n<result>move_forward</result>"
        ])
        self._call_count = 0
        self._system_prompt = system_prompt
        self._use_history = use_history
        self._decoding_params: dict[str, Any] = {}
        self._last_prompt: str | None = None

    @property
    def MODEL_ID(self) -> str:
        return "mock/MockLLM"

    def __call__(
        self,
        prompt: str,
        image: Any = None,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        self._last_prompt = prompt
        resp = self._responses[self._call_count % len(self._responses)]
        self._call_count += 1
        return resp

    def clone(self) -> "MockLLM":
        rv = MockLLM(
            system_prompt=self._system_prompt,
            use_history=self._use_history,
            responses=list(self._responses),
        )
        rv._decoding_params = dict(self._decoding_params)
        return rv

    def reset(self, system_prompt: str | None = None, use_history: bool = True) -> None:
        self._system_prompt = system_prompt
        self._use_history = use_history


class MockVLM(AbstractVLM):
    # mock VLM returning scripted responses; accepts an optional image

    def __init__(
        self,
        system_prompt: str | None = None,
        use_history: bool = True,
        responses: list[str] | None = None,
    ) -> None:
        self._responses = list(responses or [
            "I see a corridor with objects ahead."
        ])
        self._call_count = 0
        self._system_prompt = system_prompt
        self._use_history = use_history
        self._decoding_params: dict[str, Any] = {}
        self._last_prompt: str | None = None

    @property
    def MODEL_ID(self) -> str:
        return "mock/MockVLM"

    def __call__(
        self,
        prompt: str,
        image: Image.Image | None = None,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        self._last_prompt = prompt
        resp = self._responses[self._call_count % len(self._responses)]
        self._call_count += 1
        return resp

    def clone(self) -> "MockVLM":
        rv = MockVLM(
            system_prompt=self._system_prompt,
            use_history=self._use_history,
            responses=list(self._responses),
        )
        rv._decoding_params = dict(self._decoding_params)
        return rv

    def reset(self, system_prompt: str | None = None, use_history: bool = True) -> None:
        self._system_prompt = system_prompt
        self._use_history = use_history


