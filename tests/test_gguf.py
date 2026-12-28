"""Phase 5 GGUF export: commands, parsing and checks, with a fake runner instead of llama.cpp (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sfm import fixtures
from sfm.export import gguf


def _fake_src(root: Path) -> Path:
    (root / "conversion").mkdir(parents=True)
    (root / "conversion" / "gemma.py").write_text(
        '@ModelBase.register("Gemma3ForCausalLM", "Gemma3ForConditionalGeneration")\nclass Gemma3Model: pass\n'
        "@ModelBase.register('Gemma2ForCausalLM')\nclass Gemma2Model: pass\n",
        encoding="utf-8",
    )
    (root / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    return root


def test_supported_architectures_and_check_support(tmp_path):
    src = _fake_src(tmp_path / "src")
    assert gguf.supported_architectures(src) == {
        "Gemma3ForCausalLM",
        "Gemma3ForConditionalGeneration",
        "Gemma2ForCausalLM",
    }
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["Gemma3ForCausalLM"]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="tokenizer.model"):
        gguf.check_support(src, model)
    (model / "tokenizer.model").write_bytes(b"x")
    assert gguf.check_support(src, model) == "Gemma3ForCausalLM"
    (model / "config.json").write_text(json.dumps({"architectures": ["MambaForCausalLM"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="no converter"):
        gguf.check_support(src, model)


def test_clone_fetches_the_pinned_commit_once(tmp_path):
    calls = []

    def runner(cmd, capture=False, **kw):
        calls.append([str(c) for c in cmd])
        return gguf.LLAMA_CPP_COMMIT + "\n" if "rev-parse" in cmd else ""

    dest = tmp_path / "llama.cpp"
    gguf.clone(dest, runner=runner)
    assert ["fetch", "-q", "--depth", "1", "origin", gguf.LLAMA_CPP_COMMIT] == calls[2][3:]
    assert calls[3][-1] == "FETCH_HEAD"
    (dest / ".git").mkdir()
    calls.clear()
    gguf.clone(dest, runner=runner)
    assert len(calls) == 1 and "rev-parse" in calls[0]  # already at the commit: nothing fetched


def test_commands():
    cmd = [str(c) for c in gguf.convert_command("src", "model", "out.gguf", "q8_0")]
    assert cmd[1].endswith("convert_hf_to_gguf.py") and cmd[-2:] == ["--outtype", "q8_0"]
    configure, build = ([str(c) for c in x] for x in gguf.build_commands("src", 4))
    assert "-DGGML_CUDA=OFF" in configure and build[-3:] == list(gguf.TOOLS) and "4" in build


def test_parse_ids_and_first_difference():
    assert gguf.parse_ids("load info\n[2, 105, 4521]\n") == [2, 105, 4521]
    with pytest.raises(ValueError):
        gguf.parse_ids("error: could not load")
    assert gguf.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert gguf.first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert gguf.first_difference([1, 2], [1, 2, 3]) == 2


class _Tok:
    def encode(self, text):
        return [2] + [ord(c) for c in text]


def test_tokenizer_check_reports_mismatches(tmp_path):
    def runner(cmd, capture=False, **kw):
        text = Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8")
        ids = [2] + [ord(c) for c in text]
        if "x" in text:
            ids[1] = 0
        return f"[{', '.join(map(str, ids))}]\n"

    ok = gguf.tokenizer_check("src", "m.gguf", _Tok(), ["ab", "ශ්‍රී\n"], runner)
    assert ok == {"texts": 2, "mismatches": 0, "examples": [], "passed": True}
    bad = gguf.tokenizer_check("src", "m.gguf", _Tok(), ["ab", "xy"], runner)
    assert bad["mismatches"] == 1 and bad["examples"][0]["at"] == 1 and not bad["passed"]


def _chat_tok(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    from sfm.finetune.sft_data import CHAT_TEMPLATE

    tok = fixtures.tiny_chat_tokenizer(["abc def ghi"] * 20)
    tok.chat_template = CHAT_TEMPLATE
    return tok


def _meta(tok, **over):
    names = {i: tok.convert_ids_to_tokens(i) for i in range(len(tok))}
    meta = {
        "architecture": "gemma3",
        "vocab": len(tok),
        "token": lambda i: names[i],
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "padding_token_id": tok.pad_token_id,
        "add_bos_token": True,
        "chat_template": tok.chat_template,
    }
    return meta | over


def test_metadata_check(tmp_path):
    tok = _chat_tok(tmp_path)
    assert gguf.metadata_check(_meta(tok), tok, len(tok))["passed"]
    bad = gguf.metadata_check(_meta(tok, add_bos_token=False, chat_template=None), tok, len(tok))
    assert not bad["passed"] and len(bad["problems"]) == 2
    swapped = _meta(tok, token=lambda i: "<eos>" if i == tok.bos_token_id else tok.convert_ids_to_tokens(i))
    assert any("not <bos>" in p for p in gguf.metadata_check(swapped, tok, len(tok))["problems"])
    assert not gguf.metadata_check(_meta(tok), tok, len(tok) + 1)["passed"]


def test_export_with_a_fake_llama_cpp(tmp_path, monkeypatch):
    tok = _chat_tok(tmp_path)
    model = tmp_path / "sfm-tiny-it"
    tok.save_pretrained(model)
    (model / "config.json").write_text(
        json.dumps({"architectures": ["Gemma3ForCausalLM"], "vocab_size": len(tok)}), encoding="utf-8"
    )
    (model / "tokenizer.model").write_bytes(b"x")
    src = _fake_src(tmp_path / "llama.cpp")
    (src / ".git").mkdir()
    for t in gguf.TOOLS:
        p = gguf.binary(src, t)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    calls = []

    def runner(cmd, capture=False, **kw):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        if "rev-parse" in cmd:
            return gguf.LLAMA_CPP_COMMIT
        if cmd[1].endswith("convert_hf_to_gguf.py"):
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"g" * 100)
        elif cmd[0].endswith(("llama-quantize", "llama-quantize.exe")):
            Path(cmd[2]).write_bytes(b"q" * 50)
        elif cmd[0].endswith(("llama-tokenize", "llama-tokenize.exe")):
            text = Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8")
            return json.dumps(tok.encode(text)) + "\n"
        elif cmd[0].endswith(("llama-completion", "llama-completion.exe")):
            assert "-no-cnv" in cmd and cmd[cmd.index("--temp") + 1] == "0" and "--log-disable" not in cmd
            return "\x1b[33m\x1b[0m an answer \n"
        return ""

    monkeypatch.setattr(gguf, "read_metadata", lambda s, f: _meta(tok))
    rep = gguf.export(str(model), tmp_path / "out", src, prompts=["abc?", "def?"], runner=runner)
    assert rep["passed"] and set(rep["files"]) == {"f16", "q8_0", "Q4_K_M"}
    assert rep["files"]["Q4_K_M"]["file"] == "sfm-tiny-it-Q4_K_M.gguf" and rep["files"]["Q4_K_M"]["bytes"] == 50
    assert rep["files"]["f16"]["samples"][0] == {"prompt": "abc?", "answer": "an answer"}
    assert json.loads((tmp_path / "out" / "gguf_report.json").read_text(encoding="utf-8"))["passed"]
    quant = [c for c in calls if c[0].endswith(("llama-quantize", "llama-quantize.exe"))]
    assert len(quant) == 1 and quant[0][1].endswith("-f16.gguf") and quant[0][-1] == "Q4_K_M"
    n = len(calls)
    gguf.export(str(model), tmp_path / "out", src, prompts=["abc?"], runner=runner)
    assert not any(c[1].endswith("convert_hf_to_gguf.py") for c in calls[n:])  # files exist: not converted again


def test_sh_raises_with_the_log_tail(tmp_path):
    import sys

    assert gguf.sh([sys.executable, "-c", "print('out')"], capture=True).strip() == "out"
    with pytest.raises(RuntimeError, match="boom"):
        gguf.sh([sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(2)"], capture=True)
