from __future__ import annotations

import argparse
import atexit
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from urllib.parse import urlparse

import httpx
import ollama

from core.credit_analysis import CreditAnalysis
from core.decision_tree import MODEL_PATH, load_data, load_model, save_model, train
from llm.assistant import CreditAssistant, format_profile
from llm.extractor import DEFAULT_MODEL


DEFAULT_MODEL_REPO_URL = "https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF/resolve/main"
DEFAULT_MODEL_FILES = (
    "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
    "MTP/mtp-gemma-4-E2B-it-Q8_0.gguf",
)
DEFAULT_MODEL_MODELFILE = """\
FROM ./gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf
DRAFT ./mtp-gemma-4-E2B-it-Q8_0.gguf
TEMPLATE {{ .Prompt }}
RENDERER gemma4
PARSER gemma4
PARAMETER draft_num_predict 3
PARAMETER temperature 1
PARAMETER top_k 64
PARAMETER top_p 0.95
PARAMETER stop "<turn|>"
"""


def _installed_models(client: ollama.Client) -> list[str]:
    response = client.list()
    names = []
    for item in response.models:
        name = item.model or item.name
        if name:
            names.append(name)
    return names


def _canonical_model(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def _is_same_model(a: str, b: str) -> bool:
    return _canonical_model(a) == _canonical_model(b)


def _model_available(model: str, installed: list[str]) -> bool:
    return any(_is_same_model(name, model) for name in installed)


def _is_local_host() -> bool:
    target = (os.getenv("OLLAMA_HOST") or "http://localhost:11434").strip()
    if "://" not in target:
        target = "http://" + target
    return urlparse(target).hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _install_hint() -> str:
    if sys.platform == "win32":
        return "winget install Ollama.Ollama  (ou https://ollama.com/download)"
    if sys.platform == "darwin":
        return "brew install ollama  (ou https://ollama.com/download)"
    return "curl -fsSL https://ollama.com/install.sh | sh  (ou https://ollama.com/download)"


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _start_local_ollama(client: ollama.Client, timeout_s: float = 10.0) -> list[str] | None:
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        print("Ollama não encontrado no sistema.")
        print("Instale o Ollama primeiro:", _install_hint())
        return None

    print("Servidor Ollama não está rodando. Iniciando `ollama serve`...")
    proc = subprocess.Popen(
        [ollama_bin, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    atexit.register(_stop_server, proc)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print("O servidor Ollama encerrou inesperadamente ao iniciar.")
            return None
        try:
            return _installed_models(client)
        except Exception:
            time.sleep(0.3)

    _stop_server(proc)
    print("Tempo esgotado aguardando o servidor Ollama iniciar.")
    return None


def _download_file(url: str, dest: Path) -> None:
    completed = 0
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        try:
            with dest.open("wb") as file:
                for chunk in response.iter_bytes(1024 * 1024):
                    file.write(chunk)
                    completed += len(chunk)
                    mb = completed / (1024 * 1024)
                    progress = (
                        f"{min(100.0, completed / total * 100):5.1f}% ({mb:.0f}/{total / (1024 * 1024):.0f} MB)"
                        if total
                        else f"{mb:.0f} MB"
                    )
                    print(f"\r  {dest.name}: {progress}", end="", flush=True)
        finally:
            if completed:
                print()
        if total and completed != total:
            raise RuntimeError(f"Download incompleto ({completed}/{total} bytes).")


def _confirm_and_install_default_model(model: str) -> bool:
    print(f"Modelo '{model}' não encontrado localmente no Ollama.")
    try:
        answer = input(f"Deseja baixar e instalar '{model}' do Hugging Face agora? [s/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False

    if answer not in ("s", "sim", "y", "yes"):
        print(f"Download cancelado. Origem: {DEFAULT_MODEL_REPO_URL}")
        return False

    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        print("CLI do Ollama não encontrado no PATH. Instale primeiro:", _install_hint())
        return False

    try:
        with tempfile.TemporaryDirectory(prefix="ollama-gemma4-") as tmpdir:
            tmp_path = Path(tmpdir)
            for rel_path in DEFAULT_MODEL_FILES:
                _download_file(f"{DEFAULT_MODEL_REPO_URL}/{rel_path}", tmp_path / Path(rel_path).name)

            (tmp_path / "Modelfile").write_text(DEFAULT_MODEL_MODELFILE, encoding="utf-8", newline="\n")
            print(f"Instalando '{model}' no Ollama...")
            proc = subprocess.run([ollama_bin, "create", model, "-f", "Modelfile"], cwd=tmpdir, check=False)
            if proc.returncode != 0:
                print(f"Falha ao instalar '{model}' no Ollama (código {proc.returncode}).")
                return False

        print(f"Modelo '{model}' pronto!")
        return True
    except KeyboardInterrupt:
        print("Instalação interrompida pelo usuário.")
        return False
    except Exception as exc:
        print(f"Falha ao baixar/instalar '{model}': {exc}")
        return False


def _connect_ollama(client: ollama.Client) -> list[str] | None:
    try:
        return _installed_models(client)
    except Exception as exc:
        if not _is_local_host():
            print(f"Não foi possível conectar ao Ollama remoto ({exc}).")
            return None
        return _start_local_ollama(client)


def _choose_model(installed: list[str], current: str | None = None) -> str | None:
    other_installed = [name for name in installed if not _is_same_model(name, DEFAULT_MODEL)]
    if not other_installed:
        return DEFAULT_MODEL

    options = [DEFAULT_MODEL, *other_installed]
    default_target = current or DEFAULT_MODEL
    default_idx = next(
        (i for i, name in enumerate(options, start=1) if _is_same_model(name, default_target)),
        1,
    )

    print("\nEscolha o modelo local:")
    for idx, name in enumerate(options, start=1):
        if idx == 1:
            tag = " [recomendado]" if _model_available(name, installed) else " [recomendado, requer download]"
        else:
            tag = ""
        print(f"  {idx}. {name}{tag}")

    while True:
        try:
            choice = input(f"Opção [{default_idx}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not choice:
            return options[default_idx - 1]
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print(f"Opção inválida. Digite um número de 1 a {len(options)}.")


def _ensure_model(model: str, installed: list[str]) -> bool:
    if _model_available(model, installed):
        return True
    return _confirm_and_install_default_model(model)


def _choose_and_ensure_model(installed: list[str], current: str | None = None) -> str | None:
    while True:
        model = _choose_model(installed, current)
        if not model:
            return None
        if _ensure_model(model, installed):
            return model
        if not installed:
            return None


SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


@contextmanager
def _loading_status(message: str):
    if not sys.stdout.isatty():
        print(message)
        yield
        return

    stop = threading.Event()

    def _animate() -> None:
        for frame in itertools.cycle(SPINNER_FRAMES):
            print(f"\r{frame} {message}", end="", flush=True)
            if stop.wait(0.08):
                break

    thread = threading.Thread(target=_animate, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        print("\r" + " " * (len(message) + 2) + "\r", end="", flush=True)


def _preload_model(client: ollama.Client, model: str) -> bool:
    try:
        with _loading_status(f"Carregando {model}..."):
            client.chat(model=model, messages=[])
        return True
    except KeyboardInterrupt:
        print("Carregamento cancelado.")
    except Exception as exc:
        print(f"Falha ao carregar o modelo '{model}': {exc}")
    return False


def _load_analysis() -> CreditAnalysis:
    if MODEL_PATH.exists():
        clf = load_model()
    else:
        print("Modelo de árvore não encontrado; treinando e salvando...")
        clf, _, _ = train()
        save_model(clf)
    X, _ = load_data()
    return CreditAnalysis.from_model(clf, X)


def _print_debug(debug: dict | None) -> None:
    if not debug:
        return
    print("\n--- [DEBUG Z3] ---")
    print("Ação:", debug.get("action"))
    print("Extração:", json.dumps(debug.get("extraction", {}), ensure_ascii=False))
    if "z3_result" in debug:
        print("Fatos enviados:", json.dumps(debug.get("facts_sent", {}), ensure_ascii=False))
        print("Retorno Z3:", json.dumps(debug["z3_result"], ensure_ascii=False))
    print("------------------")


def main() -> int:
    parser = argparse.ArgumentParser(description="CLI de análise de risco de crédito (LLM + Z3)")
    parser.add_argument("--debug", action="store_true", help="Exibe a extração e o resultado bruto do Z3 a cada turno")
    args = parser.parse_args()

    client = ollama.Client()
    installed = _connect_ollama(client)
    if installed is None:
        return 1

    model = _choose_and_ensure_model(installed)
    if not model:
        return 1

    analysis = _load_analysis()
    print()
    if not _preload_model(client, model):
        return 1

    assistant = CreditAssistant(analysis, model=model, client=client)
    debug = args.debug

    print("=== Assistente de Análise de Crédito ===")
    print(f"Modelo: {assistant.model}")
    print("Comandos: /dados  /limpar  /modelo  /debug  /sair")

    while True:
        try:
            message = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando.")
            return 0

        if not message:
            continue

        cmd = message.lower()
        if cmd in ("/sair", "/exit", "/quit"):
            print("Encerrando.")
            return 0
        if cmd == "/dados":
            print("\nDados informados:\n" + format_profile(assistant.facts))
            if assistant.pending_action:
                print(f"(Ação pendente: {assistant.pending_action})")
            continue
        if cmd == "/limpar":
            assistant.reset()
            print("Dados da sessão limpos.")
            continue
        if cmd == "/modelo":
            installed = _connect_ollama(client)
            if installed is None:
                continue
            other_installed = [name for name in installed if not _is_same_model(name, DEFAULT_MODEL)]
            if not other_installed:
                print(
                    f"Apenas '{assistant.model}' está disponível localmente. "
                    "Para usar outro modelo, instale-o via `ollama pull <modelo>`."
                )
                continue
            chosen = _choose_and_ensure_model(installed, current=assistant.model)
            if chosen and (_is_same_model(chosen, assistant.model) or _preload_model(client, chosen)):
                assistant.model = chosen
                print(f"Modelo alterado para: {assistant.model}")
            continue
        if cmd == "/debug":
            debug = not debug
            print(f"Modo debug {'ativado' if debug else 'desativado'}.")
            continue

        print("\nAssistente: ", end="", flush=True)
        try:
            for chunk in assistant.chat_stream(message):
                print(chunk, end="", flush=True)
            print()
            if debug:
                _print_debug(assistant.last_debug)
        except Exception as exc:
            print(f"\n[Erro ao consultar o Ollama: {exc}]")


if __name__ == "__main__":
    raise SystemExit(main())

