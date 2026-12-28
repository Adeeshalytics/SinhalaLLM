"""GGUF export of the Phase 5 chat model with llama.cpp, plus checks (CPU only; notebook 05b).

    python -m sfm.export.gguf --model USER/sfm-gemma3-1b-si-it --out work/gguf \
        --push-to USER/sfm-gemma3-1b-si-it-GGUF

Steps:
  1. llama.cpp at a pinned commit (LLAMA_CPP_COMMIT), checked to register the model's architecture in
     its converter (`Gemma3ForCausalLM` is in conversion/gemma.py at that commit, seen 2026-12-28).
  2. convert_hf_to_gguf.py (Python only) writes f16 and q8_0 from the float32 merged weights.
  3. llama-quantize, llama-tokenize and llama-completion are built on the CPU with cmake;
     llama-quantize makes Q4_K_M from the f16 file.
  4. Checks on every file: its tokenizer gives the same ids as the Hugging Face tokenizer on Sinhala,
     Romanized, mixed and English texts (llama-tokenize --ids, which does not parse special tokens);
     its metadata holds the special tokens at the Hugging Face ids (<bos>, <eos>, <pad>, the two turn
     tokens), adds <bos> and carries the chat template (read with the checkout's gguf-py); greedy
     answers to a few fixed prompts (llama-completion, which does parse the turn tokens), kept in the
     report.
  5. gguf_report.json; the files are pushed to a private model repo only if the tokenizer check passed.

Commands go through `runner` so tests can check them without llama.cpp.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_COMMIT = "6a1e889f728c662bff50916d71152465b059c69f"  # master on 2026-12-28
TOOLS = ("llama-quantize", "llama-tokenize", "llama-completion")
CONVERT_TYPES = ("f16", "q8_0")  # written by convert_hf_to_gguf.py
QUANT_TYPES = ("Q4_K_M",)  # written by llama-quantize from the f16 file
CHECK_TEXTS = [
    "ශ්‍රී ලංකාව ඉන්දියන් සාගරයේ පිහිටි සුන්දර දූපතකි. එහි අගනුවර ශ්‍රී ජයවර්ධනපුර කෝට්ටේ ය.",
    "mama heta udeta gedara yanawa, oyath enawada?",
    "මගේ phone එක slow වෙලා, මට update එකක් කරන්න ඕනේ.",
    "The quick brown fox jumps over the lazy dog. 1,234.56 + 7 = ?",
    "  leading spaces,\ttabs and\nnew lines  ",
    "ආයුබෝවන්! 😀 ok?",
]

Runner = Callable[..., str]


def sh(cmd: list, cwd: str | Path | None = None, timeout: float | None = None, capture: bool = False) -> str:
    """Run a command (stdin closed). With capture=True return its stdout and keep its log (stderr)
    out of the notebook unless it fails. Raises on a non-zero exit, with the end of the log."""
    print("[gguf] $", " ".join(str(c) for c in cmd)[:300].replace("\n", " "), flush=True)
    r = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r.returncode != 0:
        tail = (r.stderr or "")[-2000:]
        raise RuntimeError(f"{Path(str(cmd[0])).name} exited with {r.returncode}\n{tail}")
    return r.stdout or ""


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def clone(dest: str | Path, commit: str = LLAMA_CPP_COMMIT, runner: Runner = sh) -> Path:
    """llama.cpp at exactly `commit` (a shallow fetch of that one commit)."""
    dest = Path(dest)
    if (dest / ".git").exists():
        if runner(["git", "-C", dest, "rev-parse", "HEAD"], capture=True).strip() == commit:
            return dest
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    runner(["git", "init", "-q", dest])
    runner(["git", "-C", dest, "remote", "add", "origin", LLAMA_CPP_REPO])
    runner(["git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", commit])
    runner(["git", "-C", dest, "checkout", "-q", "--detach", "FETCH_HEAD"])
    return dest


def supported_architectures(src: str | Path) -> set[str]:
    """Architectures registered with `@ModelBase.register(...)` in the converter's sources."""
    src = Path(src)
    files = list((src / "conversion").glob("*.py")) + [src / "convert_hf_to_gguf.py"]
    names: set[str] = set()
    for f in files:
        if f.exists():
            for args in re.findall(r"@ModelBase\.register\(([^)]*)\)", f.read_text(encoding="utf-8")):
                names.update(re.findall(r"[\"']([A-Za-z0-9_]+)[\"']", args))
    return names


def model_architecture(model_dir: str | Path) -> str:
    return json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))["architectures"][0]


def check_support(src: str | Path, model_dir: str | Path) -> str:
    arch = model_architecture(model_dir)
    if arch not in supported_architectures(src):
        raise RuntimeError(f"llama.cpp at {LLAMA_CPP_COMMIT[:10]} has no converter for {arch}")
    if not (Path(model_dir) / "tokenizer.model").exists():
        raise FileNotFoundError(f"{model_dir} has no tokenizer.model, which the Gemma converter reads")
    return arch


def convert_command(src: str | Path, model_dir: str | Path, out: str | Path, outtype: str) -> list:
    return [sys.executable, Path(src) / "convert_hf_to_gguf.py", model_dir, "--outfile", out, "--outtype", outtype]


def build_commands(src: str | Path, jobs: int) -> list[list]:
    src = Path(src)
    configure = ["cmake", "-S", src, "-B", src / "build", "-DCMAKE_BUILD_TYPE=Release"]
    configure += ["-DGGML_CUDA=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TESTS=OFF"]
    return [configure, ["cmake", "--build", src / "build", "--config", "Release", "-j", str(jobs), "--target", *TOOLS]]


def binary(src: str | Path, name: str) -> Path:
    return Path(src) / "build" / "bin" / (name + (".exe" if os.name == "nt" else ""))


def build_tools(src: str | Path, runner: Runner = sh) -> None:
    if all(binary(src, t).exists() for t in TOOLS):
        return
    if shutil.which("cmake") is None:
        runner([sys.executable, "-m", "pip", "install", "-q", "cmake"])
    for cmd in build_commands(src, os.cpu_count() or 2):
        runner(cmd)


def parse_ids(stdout: str) -> list[int]:
    """The `[1, 2, 3]` line that `llama-tokenize --ids` prints."""
    for line in reversed(stdout.strip().splitlines()):
        if line.startswith("["):
            return json.loads(line)
    raise ValueError(f"no id list in llama-tokenize output: {stdout[-300:]!r}")


def gguf_ids(src: str | Path, gguf: str | Path, text: str, runner: Runner = sh) -> list[int]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="") as f:
        f.write(text)
    try:
        cmd = [binary(src, "llama-tokenize"), "-m", gguf, "-f", f.name, "--ids", "--no-escape", "--log-disable"]
        return parse_ids(runner(cmd, capture=True, timeout=300))
    finally:
        os.unlink(f.name)


def first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def tokenizer_check(src, gguf, hf_tok, texts: list[str], runner: Runner = sh) -> dict:
    """The GGUF tokenizer against the HF one on plain text (both add <bos>)."""
    bad = []
    for t in texts:
        want, got = hf_tok.encode(t), gguf_ids(src, gguf, t, runner)
        i = first_difference(want, got)
        if i is not None:
            bad.append({"text": t[:80], "at": i, "hf": want[max(0, i - 2) : i + 3], "gguf": got[max(0, i - 2) : i + 3]})
    return {"texts": len(texts), "mismatches": len(bad), "examples": bad[:5], "passed": not bad}


def completion(src, gguf, prompt: str, n: int = 96, runner: Runner = sh) -> str:
    from sfm.finetune.sft_data import chat_prompt

    # no --log-disable here: it also mutes the generated text, which llama-completion prints as log output
    cmd = [binary(src, "llama-completion"), "-m", gguf, "-p", chat_prompt(prompt), "-n", n, "--temp", "0"]
    cmd += ["--seed", "0", "-no-cnv", "--no-display-prompt", "--no-escape", "--color", "off"]
    cmd += ["-t", os.cpu_count() or 2]
    return ANSI.sub("", runner(cmd, capture=True, timeout=900)).strip()


def read_metadata(src: str | Path, gguf: str | Path) -> dict:
    """Tokenizer metadata of a GGUF file, read with the gguf-py package of the llama.cpp checkout."""
    sys.path.insert(0, str(Path(src) / "gguf-py"))
    try:
        from gguf import GGUFReader
    finally:
        sys.path.pop(0)
    r = GGUFReader(str(gguf))
    f = r.fields
    tokens = f["tokenizer.ggml.tokens"]
    keys = ("bos_token_id", "eos_token_id", "padding_token_id", "add_bos_token")
    return {
        "architecture": f["general.architecture"].contents(),
        "vocab": len(tokens.data),
        "token": lambda i: tokens.contents(i),
        **{k: f[f"tokenizer.ggml.{k}"].contents() for k in keys if f"tokenizer.ggml.{k}" in f},
        "chat_template": f["tokenizer.chat_template"].contents() if "tokenizer.chat_template" in f else None,
    }


def metadata_check(meta: dict, hf_tok, vocab_size: int) -> dict:
    """Special tokens, <bos> handling and chat template of the GGUF against the HF tokenizer.

    `vocab_size` is the model's (config.json): the HF tokenizer lists one token more than Gemma 3's
    262,144 embedding rows (<image_soft_token>, id 262144), which the converter leaves out.
    """
    from sfm.finetune.sft_data import special_ids

    ids = special_ids(hf_tok)
    problems = []
    for name, i in (("<bos>", ids["bos"]), ("<eos>", hf_tok.eos_token_id), ("<pad>", ids["pad"])):
        if meta["token"](i) != hf_tok.convert_ids_to_tokens(i):
            problems.append(f"token {i} is {meta['token'](i)!r}, not {name}")
    for name, i in (("<start_of_turn>", ids["sot"]), ("<end_of_turn>", ids["eot"])):
        if meta["token"](i) != name:
            problems.append(f"token {i} is {meta['token'](i)!r}, not {name}")
    expect = {"bos_token_id": ids["bos"], "eos_token_id": hf_tok.eos_token_id, "add_bos_token": True}
    problems += [f"{k} is {meta.get(k)!r}, not {v!r}" for k, v in expect.items() if meta.get(k) != v]
    if meta["vocab"] != vocab_size:
        problems.append(f"vocab {meta['vocab']} != the model's {vocab_size}")
    if not meta.get("chat_template") or meta["chat_template"] != hf_tok.chat_template:
        problems.append("chat template missing or different")
    return {"problems": problems, "passed": not problems, "architecture": meta["architecture"]}


def export(
    model: str,
    out: str | Path,
    src: str | Path,
    token: str | None = None,
    prompts: list[str] | None = None,
    extra_texts: list[str] | None = None,
    runner: Runner = sh,
) -> dict:
    """Write the GGUF files and gguf_report.json to `out`. Returns the report."""
    from transformers import AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model)
    if not model_dir.is_dir():
        from huggingface_hub import snapshot_download

        model_dir = Path(snapshot_download(model, local_dir=str(out.parent / "hf-model"), token=token))
    name = Path(model).name
    src = clone(src, runner=runner)
    arch = check_support(src, model_dir)
    files = {}
    for q in CONVERT_TYPES:
        files[q] = out / f"{name}-{q}.gguf"
        if not files[q].exists():
            runner(convert_command(src, model_dir, files[q], q))
    build_tools(src, runner)
    for q in QUANT_TYPES:
        files[q] = out / f"{name}-{q}.gguf"
        if not files[q].exists():
            runner([binary(src, "llama-quantize"), files["f16"], files[q], q])
    hf_tok = AutoTokenizer.from_pretrained(str(model_dir))
    vocab_size = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"]
    prompts = prompts or ["ශ්‍රී ලංකාවේ අගනුවර කුමක්ද?", "kiribath hadanne kohomada?", "What is the capital of Sri Lanka?"]
    texts = CHECK_TEXTS + prompts + list(extra_texts or [])
    report: dict = {
        "model": model,
        "architecture": arch,
        "llama_cpp": {"repo": LLAMA_CPP_REPO, "commit": LLAMA_CPP_COMMIT},
        "files": {},
    }
    for q, f in files.items():
        check = tokenizer_check(src, f, hf_tok, texts, runner)
        meta = metadata_check(read_metadata(src, f), hf_tok, vocab_size)
        answers = [{"prompt": p, "answer": completion(src, f, p, runner=runner)} for p in prompts]
        report["files"][q] = {
            "file": f.name,
            "bytes": f.stat().st_size,
            "tokenizer_check": check,
            "metadata_check": meta,
            "samples": answers,
        }
        print(
            f"[gguf] {f.name}: {f.stat().st_size / 1e9:.2f} GB, tokenizer {check['mismatches']} mismatches, "
            f"metadata problems {meta['problems']}"
        )
    report["passed"] = all(
        v["tokenizer_check"]["passed"] and v["metadata_check"]["passed"] for v in report["files"].values()
    )
    (out / "gguf_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> dict:
    from sfm.env import get_secret

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="local folder or Hub repo of the merged chat model")
    p.add_argument("--out", required=True)
    p.add_argument("--src", default=None, help="llama.cpp checkout (default: <out>/../llama.cpp)")
    p.add_argument("--push-to", default=None, help="private model repo for the GGUF files")
    a = p.parse_args(argv)
    token = get_secret("HF_TOKEN")
    out = Path(a.out)
    report = export(a.model, out, a.src or out.parent / "llama.cpp", token)
    if not report["passed"]:
        raise RuntimeError(f"GGUF checks failed; nothing pushed. See {out / 'gguf_report.json'}")
    if a.push_to:
        from sfm.hub import push_folder

        push_folder(out, a.push_to, repo_type="model", token=token, message="GGUF export", squash=True)
    return report


if __name__ == "__main__":
    main()
