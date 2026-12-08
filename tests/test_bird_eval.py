"""Unit tests for `benchmark/bird_eval.py` batching, vLLM backend, resume, and isolation."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BIRD_EVAL_PATH = REPO_ROOT / "benchmark" / "bird_eval.py"


@pytest.fixture(scope="module")
def bird_eval() -> ModuleType:
    """Load `benchmark/bird_eval.py` once for all unit tests in this module."""
    spec = importlib.util.spec_from_file_location("bird_eval", BIRD_EVAL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _SliceableRow:
    def __init__(self, data: list[int]) -> None:
        self._data = data

    def __getitem__(self, item: slice) -> _SliceableRow:
        return _SliceableRow(self._data[item])

    def tolist(self) -> list[int]:
        return list(self._data)


class _FakeTensor:
    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def to(self, _device: Any) -> _FakeTensor:
        return self

    def __getitem__(self, idx: int) -> _SliceableRow:
        return _SliceableRow(self._rows[idx])


class _FakeBatchEncoding(dict[str, Any]):
    def to(self, _device: Any) -> _FakeBatchEncoding:
        return self


def _install_fake_hf(
    monkeypatch: pytest.MonkeyPatch,
    *,
    eos_token_id: int | list[int] | None,
    pad_token_id: int | None,
    chat_template: str | None = "mock-template",
    gen_config_eos: int | list[int] | None = None,
    cuda_available: bool = False,
    reject_dtype_kwarg: bool = False,
    output_tokens_fn: Any = None,
) -> dict[str, Any]:
    """Install strict fake `torch` and `transformers` modules for HF backend tests."""
    state: dict[str, Any] = {
        "tokenizer_calls": [],
        "from_pretrained_kwargs": [],
        "generate_calls": [],
        "tokenizer": None,
    }

    class FakeTokenizer:
        def __init__(self) -> None:
            self.eos_token_id = eos_token_id
            self.pad_token_id = pad_token_id
            self.padding_side = "right"
            self.chat_template = chat_template

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            return f"<user>{messages[0]['content']}<assistant>"

        def __call__(
            self,
            prompts: list[str],
            *,
            return_tensors: str,
            padding: bool = False,
            add_special_tokens: bool = True,
        ) -> _FakeBatchEncoding:
            assert return_tensors == "pt"
            assert isinstance(prompts, list)
            expected_add_special = self.chat_template is None
            assert add_special_tokens is expected_add_special
            if padding:
                assert self.padding_side == "left"
                assert isinstance(self.pad_token_id, int)
                assert not isinstance(self.pad_token_id, bool)
            encoded = [[100 + idx, 101 + idx] for idx in range(len(prompts))]
            masks = [[1, 1] for _ in prompts]
            if padding and len(prompts) > 1:
                encoded[0] = [self.pad_token_id, *encoded[0]]  # type: ignore[list-item]
                masks[0] = [0, 1, 1]
                encoded[1] = [*encoded[1], 102]
                masks[1] = [1, 1, 1]
            state["tokenizer_calls"].append(
                {
                    "prompts": list(prompts),
                    "padding": padding,
                    "add_special_tokens": add_special_tokens,
                    "input_ids": encoded,
                    "attention_mask": masks,
                }
            )
            return _FakeBatchEncoding(
                {
                    "input_ids": _FakeTensor(encoded),
                    "attention_mask": _FakeTensor(masks),
                }
            )

        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is True
            return f"SQL:{','.join(str(x) for x in ids)}"

    class FakeTokenizerFactory:
        @staticmethod
        def from_pretrained(_model_id: str) -> FakeTokenizer:
            tok = FakeTokenizer()
            state["tokenizer"] = tok
            return tok

    class FakeModel:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=gen_config_eos)

        def eval(self) -> None:
            return None

        def to(self, _device: Any) -> FakeModel:
            return self

        def generate(self, **kwargs: Any) -> _FakeTensor:
            assert kwargs["do_sample"] is False
            assert kwargs["temperature"] is None
            assert kwargs["top_p"] is None
            assert kwargs["top_k"] is None
            pad_arg = kwargs["pad_token_id"]
            if pad_arg is not None:
                assert isinstance(pad_arg, int) and not isinstance(pad_arg, bool)
            assert "attention_mask" in kwargs
            input_ids = kwargs["input_ids"]._rows
            state["generate_calls"].append(
                {
                    "input_ids": input_ids,
                    "attention_mask": kwargs["attention_mask"]._rows,
                    "pad_token_id": pad_arg,
                    "max_new_tokens": kwargs["max_new_tokens"],
                }
            )
            if output_tokens_fn is not None:
                tails = output_tokens_fn(input_ids, kwargs["max_new_tokens"])
            else:
                tails = [[10, 11] for _ in input_ids]
            return _FakeTensor([inp + tail for inp, tail in zip(input_ids, tails, strict=True)])

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(_model_id: str, **kwargs: Any) -> FakeModel:
            state["from_pretrained_kwargs"].append(dict(kwargs))
            if reject_dtype_kwarg and "dtype" in kwargs:
                raise TypeError("unexpected keyword argument 'dtype'")
            return FakeModel()

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: cuda_available)  # type: ignore[attr-defined]
    fake_torch.backends = SimpleNamespace(  # type: ignore[attr-defined]
        mps=SimpleNamespace(is_available=lambda: False)
    )
    fake_torch.inference_mode = lambda: _NoGrad()  # type: ignore[attr-defined]

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = FakeAutoModel  # type: ignore[attr-defined]
    fake_transformers.AutoTokenizer = FakeTokenizerFactory  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return state


def _install_fake_vllm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chat_template: str | None = None,
    token_len_fn: Any = None,
    outputs_fn: Any = None,
) -> dict[str, Any]:
    """Install strict fake `vllm` module for vLLM backend tests."""
    state: dict[str, Any] = {"llm_kwargs": None, "generate_calls": []}

    class FakeVllmTokenizer:
        def __init__(self) -> None:
            self.chat_template = chat_template
            self.encode_calls: list[dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            return f"<chat>{messages[0]['content']}</chat>"

        def encode(self, prompt: str, *, add_special_tokens: bool = True) -> list[int]:
            self.encode_calls.append(
                {"prompt": prompt, "add_special_tokens": add_special_tokens}
            )
            length = token_len_fn(prompt) if token_len_fn is not None else 4
            return list(range(length))

    class FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            state["llm_kwargs"] = dict(kwargs)
            self._tok = FakeVllmTokenizer()
            state["tokenizer"] = self._tok

        def get_tokenizer(self) -> FakeVllmTokenizer:
            return self._tok

        def generate(self, prompts: list[dict[str, Any]], sampling_params: Any) -> list[Any]:
            state["generate_calls"].append(
                {"prompts": prompts, "sampling_params": sampling_params}
            )
            if outputs_fn is not None:
                return list(outputs_fn(prompts, sampling_params))
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(text=f"SELECT {idx}", finish_reason="stop")]
                )
                for idx, _ in enumerate(prompts)
            ]

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    return state


def _sample_rows(count: int = 2) -> list[dict[str, Any]]:
    return [
        {
            "question_id": idx + 1,
            "db_id": f"db{(idx % 2) + 1}",
            "difficulty": "simple",
            "question": f"Q{idx + 1}",
            "SQL": f"SELECT {idx + 1}",
        }
        for idx in range(count)
    ]


def _setup_fake_hf_hub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[dict[str, Any]],
) -> None:
    data_file = tmp_path / "mini_dev_sqlite.jsonl"
    data_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    schema_file = tmp_path / "sqlite.json"
    schema_file.write_text(
        json.dumps(
            {
                "db1": "CREATE TABLE t (id INT);",
                "db2": "CREATE TABLE u (id INT);",
            }
        ),
        encoding="utf-8",
    )
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("{engine}|{schema}|{question_block}", encoding="utf-8")

    def fake_download(*, repo_id: str, filename: str, repo_type: str) -> str:
        assert repo_type == "dataset"
        assert repo_id == "birdsql/bird_mini_dev"
        if filename.endswith("mini_dev_sqlite.jsonl"):
            return str(data_file)
        if filename.endswith("sqlite.json"):
            return str(schema_file)
        return str(prompt_file)

    fake_hf_hub = ModuleType("huggingface_hub")
    fake_hf_hub.hf_hub_download = fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)


def test_build_parser_defaults_and_new_flags(bird_eval: ModuleType) -> None:
    parser = bird_eval.build_parser()

    defaults = parser.parse_args(["generate", "--output", "out.jsonl"])
    assert defaults.backend == "hf"
    assert defaults.batch_size is None
    assert defaults.dtype == "bfloat16"
    assert defaults.max_model_len is None
    assert defaults.prefix_caching is None
    assert defaults.resume is False
    assert defaults.trust_remote_code is False
    assert defaults.language_model_only is False
    assert defaults.kv_cache_dtype is None
    assert defaults.gpu_memory_utilization is None

    custom = parser.parse_args(
        [
            "generate",
            "--output",
            "out.jsonl",
            "--backend",
            "vllm",
            "--batch-size",
            "8",
            "--dtype",
            "auto",
            "--max-model-len",
            "4096",
            "--no-prefix-caching",
            "--trust-remote-code",
            "--language-model-only",
            "--kv-cache-dtype",
            "fp8",
            "--gpu-memory-utilization",
            "0.92",
            "--resume",
        ]
    )
    assert custom.backend == "vllm"
    assert custom.batch_size == 8
    assert custom.dtype == "auto"
    assert custom.max_model_len == 4096
    assert custom.prefix_caching is False
    assert custom.trust_remote_code is True
    assert custom.language_model_only is True
    assert custom.kv_cache_dtype == "fp8"
    assert custom.gpu_memory_utilization == 0.92
    assert custom.resume is True


def test_token_id_helpers_and_truncation_edge_cases(bird_eval: ModuleType) -> None:
    assert bird_eval._eos_token_ids(SimpleNamespace(eos_token_id=None)) == set()
    assert bird_eval._eos_token_ids(SimpleNamespace(eos_token_id=7)) == {7}
    assert bird_eval._eos_token_ids(SimpleNamespace(eos_token_id=[7, 8])) == {7, 8}
    assert bird_eval._eos_token_ids(SimpleNamespace(eos_token_id=True)) == set()

    assert (
        bird_eval._resolve_pad_token_id(SimpleNamespace(pad_token_id=9, eos_token_id=[1, 2]))
        == 9
    )
    assert bird_eval._resolve_pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=5)) == 5
    assert (
        bird_eval._resolve_pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=[11, 12]))
        == 11
    )
    assert (
        bird_eval._resolve_pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=[])) is None
    )
    assert (
        bird_eval._resolve_pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=None))
        is None
    )

    # EOS at index max_new_tokens - 1 -> not truncated
    assert bird_eval._trim_and_check_truncated(
        [10, 11, 12, 8],
        max_new_tokens=4,
        eos_ids={7, 8},
        pad_token_id=None,
    ) == ([10, 11, 12], False)

    # Empty gen_ids with max_new_tokens=4 -> not truncated
    assert bird_eval._trim_and_check_truncated(
        [],
        max_new_tokens=4,
        eos_ids={2},
        pad_token_id=None,
    ) == ([], False)

    # pad_token_id=None without EOS hitting max_new_tokens -> truncated
    assert bird_eval._trim_and_check_truncated(
        [10, 11, 12, 13],
        max_new_tokens=4,
        eos_ids={2},
        pad_token_id=None,
    ) == ([10, 11, 12, 13], True)


def test_hf_iterator_list_eos_gen_config_and_remainder_batch(
    bird_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def make_outputs(input_ids: list[list[int]], _max_new: int) -> list[list[int]]:
        if len(input_ids) == 2:
            # Row 0 stops on generation_config-only EOS (15); Row 1 hits max_new_tokens=4
            return [[20, 15, 11, 11], [30, 31, 32, 33]]
        # Remainder batch (len 1) stops on tokenizer EOS (11)
        return [[40, 11, 11, 11]]

    state = _install_fake_hf(
        monkeypatch,
        eos_token_id=[11, 12],
        pad_token_id=None,
        gen_config_eos=15,
        cuda_available=True,
        reject_dtype_kwarg=True,
        output_tokens_fn=make_outputs,
    )
    rows = _sample_rows(3)
    batches = list(
        bird_eval._create_hf_batch_iterator(
            pending=rows,
            raw_prompts=["P1", "P2", "P3"],
            model_id="org/model",
            max_new_tokens=4,
            batch_size=2,
            dtype_name="float16",
        )
    )

    assert len(batches) == 2
    assert state["tokenizer"].pad_token_id == 11
    # Verify dtype= fallback to torch_dtype= and device_map="auto" on CUDA
    assert [kw for kw in state["from_pretrained_kwargs"]] == [
        {"dtype": "float16", "device_map": "auto"},
        {"torch_dtype": "float16", "device_map": "auto"},
    ]
    assert len(state["generate_calls"]) == 2
    assert len(batches[0][0]) == 2
    assert len(batches[1][0]) == 1

    r0, comp0, trunc0 = batches[0][0][0]
    r1, comp1, trunc1 = batches[0][0][1]
    r2, comp2, trunc2 = batches[1][0][0]
    assert (r0["question_id"], comp0, trunc0) == (1, "SQL:20", False)
    assert (r1["question_id"], comp1, trunc1) == (2, "SQL:30,31,32,33", True)
    assert (r2["question_id"], comp2, trunc2) == (3, "SQL:40", False)


def test_hf_iterator_single_item_no_chat_template_and_no_pad_guard(
    bird_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_hf(
        monkeypatch,
        eos_token_id=None,
        pad_token_id=None,
        chat_template=None,
    )
    rows = _sample_rows(1)
    batches = list(
        bird_eval._create_hf_batch_iterator(
            pending=rows,
            raw_prompts=["RAW_PROMPT"],
            model_id="org/model",
            max_new_tokens=4,
            batch_size=1,
            dtype_name="bfloat16",
        )
    )
    assert len(batches) == 1
    assert state["tokenizer_calls"][0]["add_special_tokens"] is True
    assert state["tokenizer_calls"][0]["padding"] is False

    # batch_size > 1 without pad_token_id or eos_token_id fails fast
    with pytest.raises(ValueError, match="pad_token_id"):
        bird_eval._create_hf_batch_iterator(
            pending=_sample_rows(2),
            raw_prompts=["A", "B"],
            model_id="org/model",
            max_new_tokens=4,
            batch_size=2,
            dtype_name="bfloat16",
        )


def test_vllm_iterator_chunks_clamping_seed_and_errors(
    bird_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Chunking, chat_template -> add_special_tokens=False, clamping, seed
    state = _install_fake_vllm(
        monkeypatch,
        chat_template="tpl",
        token_len_fn=lambda prompt: 10 if "P2" in prompt else 4,
    )
    rows = _sample_rows(3)
    batches = list(
        bird_eval._create_vllm_batch_iterator(
            pending=rows,
            raw_prompts=["P1", "P2", "P3"],
            model_id="Snowflake/Arctic-Text2SQL-R1-7B",
            max_new_tokens=100,
            chunk_size=2,
            dtype_name="bfloat16",
            max_model_len=16,
            prefix_caching=False,
            seed=99,
        )
    )
    assert state["llm_kwargs"] == {
        "model": "Snowflake/Arctic-Text2SQL-R1-7B",
        "dtype": "bfloat16",
        "max_model_len": 16,
        "enable_prefix_caching": False,
    }
    assert all(call["add_special_tokens"] is False for call in state["tokenizer"].encode_calls)
    assert len(batches) == 2
    assert len(state["generate_calls"]) == 2
    chunk0_params = state["generate_calls"][0]["sampling_params"]
    assert [sp.kwargs["max_tokens"] for sp in chunk0_params] == [12, 6]
    assert all(
        sp.kwargs["seed"] == 99 and sp.kwargs["skip_special_tokens"] is True
        for sp in chunk0_params
    )

    # 2. max_model_len=None and prefix_caching=None omit optional kwargs
    state_default = _install_fake_vllm(monkeypatch, chat_template=None)
    list(
        bird_eval._create_vllm_batch_iterator(
            pending=_sample_rows(1),
            raw_prompts=["P1"],
            model_id="org/m",
            max_new_tokens=50,
            chunk_size=64,
            dtype_name="auto",
            max_model_len=None,
            prefix_caching=None,
            seed=42,
        )
    )
    assert state_default["llm_kwargs"] == {"model": "org/m", "dtype": "auto"}
    assert state_default["tokenizer"].encode_calls[0]["add_special_tokens"] is True

    # 3. Prompt exceeding max_model_len fails before generation
    _install_fake_vllm(monkeypatch, token_len_fn=lambda _p: 20)
    with pytest.raises(ValueError, match="exceeding `--max-model-len 16`"):
        bird_eval._create_vllm_batch_iterator(
            pending=_sample_rows(1),
            raw_prompts=["TOO_LONG"],
            model_id="org/m",
            max_new_tokens=10,
            chunk_size=2,
            dtype_name="bfloat16",
            max_model_len=16,
            prefix_caching=None,
            seed=42,
        )

    # 4. Empty out.outputs raises RuntimeError
    _install_fake_vllm(
        monkeypatch,
        outputs_fn=lambda _prompts, _sp: [SimpleNamespace(outputs=[])],
    )
    with pytest.raises(RuntimeError, match="no completions"):
        list(
            bird_eval._create_vllm_batch_iterator(
                pending=_sample_rows(1),
                raw_prompts=["P1"],
                model_id="org/m",
                max_new_tokens=10,
                chunk_size=2,
                dtype_name="bfloat16",
                max_model_len=None,
                prefix_caching=None,
                seed=42,
            )
        )

    # 5. Missing vllm raises clear RuntimeError
    monkeypatch.setitem(sys.modules, "vllm", None)
    with pytest.raises(RuntimeError, match="vllm-tpu"):
        bird_eval._create_vllm_batch_iterator(
            pending=_sample_rows(1),
            raw_prompts=["P1"],
            model_id="org/m",
            max_new_tokens=10,
            chunk_size=2,
            dtype_name="bfloat16",
            max_model_len=None,
            prefix_caching=None,
            seed=42,
        )


def test_prepare_resume_state_recovery_and_validation(
    tmp_path: Path,
    bird_eval: ModuleType,
) -> None:
    # Nonexistent file -> empty set
    missing = tmp_path / "missing.jsonl"
    assert bird_eval._prepare_resume_state(
        missing, expected_model="org/m", expected_dialect="sqlite"
    ) == set()

    # Partial trailing line truncated + missing trailing newline repaired
    partial = tmp_path / "partial.jsonl"
    valid_row = json.dumps({"question_id": 1, "model": "org/m", "dialect": "sqlite"})
    partial.write_text(valid_row + '\n{"question_id": 2, "broken', encoding="utf-8")
    assert bird_eval._prepare_resume_state(
        partial, expected_model="org/m", expected_dialect="sqlite"
    ) == {1}
    assert partial.read_text(encoding="utf-8") == valid_row + "\n"

    # Valid file without trailing newline gets newline appended
    no_nl = tmp_path / "no_nl.jsonl"
    no_nl.write_text(valid_row, encoding="utf-8")
    assert bird_eval._prepare_resume_state(
        no_nl, expected_model="org/m", expected_dialect="sqlite"
    ) == {1}
    assert no_nl.read_text(encoding="utf-8") == valid_row + "\n"

    # Interior corrupt line raises ValueError
    mid_corrupt = tmp_path / "mid_corrupt.jsonl"
    mid_corrupt.write_text('{"bad\n' + valid_row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSONL line 1"):
        bird_eval._prepare_resume_state(
            mid_corrupt, expected_model="org/m", expected_dialect="sqlite"
        )

    # Model or dialect mismatch raises ValueError
    with pytest.raises(ValueError, match="existing model"):
        bird_eval._prepare_resume_state(
            no_nl, expected_model="other/m", expected_dialect="sqlite"
        )
    with pytest.raises(ValueError, match="existing dialect"):
        bird_eval._prepare_resume_state(
            no_nl, expected_model="org/m", expected_dialect="postgres"
        )


def test_run_generate_validation_resume_grouping_and_vllm_dispatch(
    tmp_path: Path,
    bird_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = bird_eval.build_parser()

    # Upfront flag validation errors
    for bad_argv in (
        ["generate", "--output", "o.jsonl", "--batch-size", "0"],
        ["generate", "--output", "o.jsonl", "--max-new-tokens", "0"],
        ["generate", "--output", "o.jsonl", "--backend", "vllm", "--max-model-len", "0"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--max-model-len", "4096"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--prefix-caching"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--language-model-only"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--kv-cache-dtype", "fp8"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--gpu-memory-utilization", "0.9"],
        ["generate", "--output", "o.jsonl", "--backend", "vllm", "--gpu-memory-utilization", "0.0"],
        ["generate", "--output", "o.jsonl", "--backend", "vllm", "--gpu-memory-utilization", "1.5"],
        ["generate", "--output", "o.jsonl", "--dialect", "oracle"],
    ):
        with pytest.raises(ValueError):
            bird_eval.run_generate(parser.parse_args(bad_argv))

    rows = _sample_rows(4)
    _setup_fake_hf_hub(tmp_path, monkeypatch, rows)

    # Failed backend init must NOT truncate existing --output
    out_file = tmp_path / "out.jsonl"
    out_file.write_text("KEEP_ME\n", encoding="utf-8")
    monkeypatch.setattr(
        bird_eval,
        "_create_hf_batch_iterator",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        bird_eval.run_generate(parser.parse_args(["generate", "--output", str(out_file)]))
    assert out_file.read_text(encoding="utf-8") == "KEEP_ME\n"

    # Batched HF run groups by (db_id, question_id) and writes full 16-key schema
    seen_hf: dict[str, Any] = {}

    def fake_hf_iter(**kwargs: Any) -> Any:
        seen_hf.update(kwargs)
        return iter([([(r, "SELECT 1", False) for r in kwargs["pending"]], 0.1)])

    monkeypatch.setattr(bird_eval, "_create_hf_batch_iterator", fake_hf_iter)
    assert (
        bird_eval.run_generate(
            parser.parse_args(["generate", "--output", str(out_file), "--batch-size", "2"])
        )
        == 0
    )
    assert [(r["db_id"], r["question_id"]) for r in seen_hf["pending"]] == [
        ("db1", 1),
        ("db1", 3),
        ("db2", 2),
        ("db2", 4),
    ]
    written = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(written) == 4
    assert set(written[0].keys()) == {
        "question_id",
        "db_id",
        "difficulty",
        "dialect",
        "question",
        "evidence",
        "schema",
        "foreign_keys",
        "gold_sql",
        "raw_completion",
        "truncated",
        "seed",
        "model",
        "extractor",
        "group_by_vibes_version",
        "sqlglot_version",
    }

    # --resume skips completed rows and returns 0 without initializing backend when all done
    monkeypatch.setattr(
        bird_eval,
        "_create_hf_batch_iterator",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("should not initialize")),
    )
    assert (
        bird_eval.run_generate(
            parser.parse_args(["generate", "--output", str(out_file), "--resume"])
        )
        == 0
    )

    # --backend vllm dispatches with default chunk size 64 and appends remaining on --resume
    partial_out = tmp_path / "vllm.jsonl"
    partial_out.write_text(
        json.dumps({"question_id": 1, "model": bird_eval.DEFAULT_MODEL, "dialect": "sqlite"})
        + "\n",
        encoding="utf-8",
    )
    seen_vllm: dict[str, Any] = {}

    def fake_vllm_iter(**kwargs: Any) -> Any:
        seen_vllm.update(kwargs)
        return iter([([(r, "SELECT 2", False) for r in kwargs["pending"]], 0.2)])

    monkeypatch.setattr(bird_eval, "_create_vllm_batch_iterator", fake_vllm_iter)
    assert (
        bird_eval.run_generate(
            parser.parse_args(
                ["generate", "--output", str(partial_out), "--backend", "vllm", "--resume"]
            )
        )
        == 0
    )
    assert seen_vllm["chunk_size"] == bird_eval.DEFAULT_VLLM_CHUNK_SIZE
    assert [r["question_id"] for r in seen_vllm["pending"]] == [3, 2, 4]
    assert len(partial_out.read_text(encoding="utf-8").splitlines()) == 4


def test_bird_eval_score_has_no_ml_imports_in_fresh_process(tmp_path: Path) -> None:
    sample_fixture = REPO_ROOT / "benchmark" / "fixtures" / "bird_sample.jsonl"
    out_json = tmp_path / "scores.json"
    script = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("bird_eval", {str(BIRD_EVAL_PATH)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rc = mod.main([
    "score",
    "--input", {str(sample_fixture)!r},
    "--output", {str(out_json)!r},
])
assert rc == 0
forbidden = {{"torch", "transformers", "vllm", "huggingface_hub", "datasets"}}
loaded = forbidden.intersection(sys.modules)
assert not loaded, f"Unexpected ML modules imported: {{sorted(loaded)}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_build_chat_prompt_inkling_thinking_off(bird_eval: Any) -> None:
    calls: list[dict[str, Any]] = []

    class FakeInklingTokenizer:
        chat_template = (
            "{%- set effort = reasoning_effort -%}"
            "<|message_user|><|content_text|><|end_message|><|message_model|><|content_text|>"
        )

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            calls.append({"messages": messages, **kwargs})
            return (
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                f"<|message_user|><|content_text|>{messages[0]['content']}<|end_message|>"
            )

    prompt = bird_eval._build_chat_prompt(
        FakeInklingTokenizer(),
        "SELECT 1",
        enable_thinking=False,
    )
    assert calls[0]["reasoning_effort"] == "none"
    assert "enable_thinking" not in calls[0]
    assert prompt.endswith("<|message_model|><|content_text|>")


def test_vllm_qwen4_python_chat_template_and_extra_flags(
    bird_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    state: dict[str, Any] = {"llm_kwargs": None, "generate_calls": []}

    class FakeQwen4Tokenizer:
        chat_template = None

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            add_generation_prompt: bool = True,
            tokenize: bool = False,
            enable_thinking: bool | None = None,
            reasoning_effort: str | None = None,
            preserve_thinking: bool | None = True,
        ) -> dict[str, list[int]] | str:
            calls.append(
                {
                    "messages": messages,
                    "add_generation_prompt": add_generation_prompt,
                    "tokenize": tokenize,
                    "enable_thinking": enable_thinking,
                    "reasoning_effort": reasoning_effort,
                    "preserve_thinking": preserve_thinking,
                }
            )
            if not tokenize:
                return f"<qwen4>{messages[0]['content']}</qwen4>"
            return {"input_ids": [248045, 846, 198]}

        def encode(self, _prompt: str, *, add_special_tokens: bool = True) -> list[int]:
            raise AssertionError("Qwen4 Python encoder path should not call tokenizer.encode")

    class FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            state["llm_kwargs"] = dict(kwargs)
            self._tok = FakeQwen4Tokenizer()

        def get_tokenizer(self) -> FakeQwen4Tokenizer:
            return self._tok

        def generate(self, prompts: list[dict[str, Any]], sampling_params: Any) -> list[Any]:
            state["generate_calls"].append(
                {"prompts": prompts, "sampling_params": sampling_params}
            )
            return [
                SimpleNamespace(outputs=[SimpleNamespace(text="SELECT 1", finish_reason="stop")])
                for _ in prompts
            ]

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    assert bird_eval._has_python_chat_template(FakeQwen4Tokenizer()) is True
    rendered = bird_eval._build_chat_prompt(
        FakeQwen4Tokenizer(), "SELECT 1", enable_thinking=False
    )
    assert rendered == "<qwen4>SELECT 1</qwen4>"
    assert calls[0]["tokenize"] is False
    assert calls[0]["enable_thinking"] is False

    batches = list(
        bird_eval._create_vllm_batch_iterator(
            pending=_sample_rows(1),
            raw_prompts=["P1"],
            model_id="Qwen/Qwen4-35B-A3B",
            max_new_tokens=64,
            chunk_size=1,
            dtype_name="bfloat16",
            max_model_len=4096,
            prefix_caching=True,
            seed=42,
            enable_thinking=False,
            trust_remote_code=True,
            language_model_only=True,
            kv_cache_dtype="fp8",
            gpu_memory_utilization=0.92,
            max_num_seqs=128,
        )
    )
    assert len(batches) == 1
    assert state["llm_kwargs"] == {
        "model": "Qwen/Qwen4-35B-A3B",
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "enable_prefix_caching": True,
        "trust_remote_code": True,
        "language_model_only": True,
        "kv_cache_dtype": "fp8",
        "gpu_memory_utilization": 0.92,
        "max_num_seqs": 128,
    }
    assert calls[1]["tokenize"] is True
    assert calls[1]["enable_thinking"] is False
    assert state["generate_calls"][0]["prompts"] == [{"prompt_token_ids": [248045, 846, 198]}]

    parser = bird_eval.build_parser()
    for bad_argv in (
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--max-num-seqs", "128"],
        ["generate", "--output", "o.jsonl", "--backend", "vllm", "--max-num-seqs", "0"],
    ):
        with pytest.raises(ValueError):
            bird_eval.run_generate(parser.parse_args(bad_argv))
