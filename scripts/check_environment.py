"""Read-only environment diagnostic; run with the project's Python interpreter.

No third-party dependency is required by the diagnostic itself. Imports run in
separate processes with timeouts so broken native libraries cannot stop the
report. Exit code 1 means a required component is missing or incompatible;
optional training/development libraries and CUDA do not affect the exit code.
"""

import importlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

# Distribution, import name, minimum version, exclusive maximum, optional.
# Bounds mirror the corresponding requirements in pyproject.toml.
LIBRARIES = (
    ("torch", "torch", "2.2", None, False),
    ("torchvision", "torchvision", "0.17", None, False),
    ("torchaudio", "torchaudio", "2.2", None, False),
    ("transformers", "transformers", "4.40", "5", False),
    ("fastapi", "fastapi", "0.110", "1", False),
    ("uvicorn", "uvicorn", "0.29", "1", False),
    ("pymongo", "pymongo", "4.6", "5", False),
    ("pydantic-settings", "pydantic_settings", "2.2", "3", False),
    ("opencv-python", "cv2", "4.9", "5", False),
    ("librosa", "librosa", "0.10.2", "1", False),
    ("scikit-learn", "sklearn", "1.4", "2", False),
    ("numpy", "numpy", "1.26", "3", False),
    ("pandas", "pandas", "2.2", "3", False),
    ("matplotlib", "matplotlib", "3.8", "4", True),
    ("seaborn", "seaborn", "0.13", "1", True),
    ("pytest", "pytest", "8", "10", True),
)
MARKER = "EMO_DIAGNOSTIC="


def run_command(command, timeout=60):
    """Capture failures, including native crashes and stalled imports."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        return False, "code {}: {}".format(result.returncode, detail[-500:])
    return True, result.stdout.strip()


def probe(module_name):
    """Internal child-process entry point; never import application modules."""
    result = {}
    try:
        module = importlib.import_module(module_name)
        result["status"] = "DISPONIBLE"
    except (Exception, SystemExit) as exc:
        result.update(status="INCOMPATIBLE", detail="{}: {}".format(type(exc).__name__, exc))
    else:
        if module_name == "torch":
            try:
                result["cuda"] = bool(module.cuda.is_available())
                result["cuda_build"] = module.version.cuda
                result["gpus"] = (
                    [module.cuda.get_device_name(i) for i in range(module.cuda.device_count())]
                    if result["cuda"] else []
                )
            except (Exception, SystemExit) as exc:
                result["cuda_error"] = "{}: {}".format(type(exc).__name__, exc)
    print(MARKER + json.dumps(result, ensure_ascii=True))


def release_tuple(version):
    """Compare stable numeric releases, including local CUDA wheel suffixes.

Unusual or prerelease versions remain explicitly unverified rather than being
silently treated as compatible. No external version parser is required.
"""
    match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:\+[A-Za-z0-9._-]+)?", version)
    if not match:
        return None
    numbers = tuple(int(part) for part in match.group(1).split("."))
    return numbers + (0,) * max(0, 4 - len(numbers))


def check_library(distribution, module, minimum, maximum):
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "ABSENT", "distribution non installee", {}
    except Exception as exc:
        return "INDETERMINE", "metadonnees illisibles: {}".format(exc), {}
    ok, output = run_command([sys.executable, "-B", str(Path(__file__).resolve()),
                              "--probe", module])
    if not ok:
        return "INCOMPATIBLE", "{}; import impossible: {}".format(version, output), {}
    try:
        line = next(line for line in reversed(output.splitlines()) if line.startswith(MARKER))
        data = json.loads(line[len(MARKER):])
    except (StopIteration, ValueError):
        return "INCOMPATIBLE", "{}; resultat d'import illisible".format(version), {}
    if data.get("status") != "DISPONIBLE":
        return "INCOMPATIBLE", "{}; {}".format(version, data.get("detail", "echec")), data
    release = release_tuple(version)
    if release is None:
        return "INDETERMINE", "{}; import OK, version non standard a verifier".format(version), data
    bounds = ">={}".format(minimum) + (",<{}".format(maximum) if maximum else "")
    if release < release_tuple(minimum) or (maximum and release >= release_tuple(maximum)):
        return "INCOMPATIBLE", "{}; attendu {}".format(version, bounds), data
    return "DISPONIBLE", "{}; import OK; attendu {}".format(version, bounds), data


def main():
    counts = Counter()
    failures = 0

    def report(name, status, detail, required=False):
        nonlocal failures
        counts[status] += 1
        if required and status != "DISPONIBLE":
            failures += 1
        print("[{}] {}: {}".format(status, name, " ".join(str(detail).split())), flush=True)

    print("=== Emo : diagnostic de l'environnement ===", flush=True)
    print("Interpreteur: {}".format(sys.executable), flush=True)
    report("Python", "DISPONIBLE" if sys.version_info[:2] == (3, 11) else "INCOMPATIBLE",
           "{} (attendu: 3.11.x)".format(sys.version.split()[0]), required=True)
    torch_info = {}
    for distribution, module, minimum, maximum, optional in LIBRARIES:
        status, detail, data = check_library(distribution, module, minimum, maximum)
        report(distribution + (" (optionnel)" if optional else ""), status, detail,
               required=not optional)
        if module == "torch":
            torch_info = data

    print("\n--- GPU et outils multimedia ---", flush=True)
    if "cuda_error" in torch_info:
        report("CUDA via PyTorch", "INCOMPATIBLE", torch_info["cuda_error"])
    elif "cuda" not in torch_info:
        report("CUDA via PyTorch", "INDETERMINE", "PyTorch absent ou non importable")
    elif torch_info["cuda"]:
        report("CUDA via PyTorch", "DISPONIBLE",
               "runtime {}; GPU: {}".format(torch_info["cuda_build"],
                                            ", ".join(torch_info["gpus"])))
    else:
        detail = ("version PyTorch sans CUDA" if not torch_info["cuda_build"]
                  else "runtime {}, aucun GPU CUDA utilisable".format(torch_info["cuda_build"]))
        report("CUDA via PyTorch", "INDISPONIBLE", detail + "; execution CPU possible")

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        ok, output = run_command(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"], timeout=10)
        report("GPU NVIDIA (nvidia-smi)", "DISPONIBLE" if ok and output else "INDETERMINE",
               output or "aucun GPU signale")
    else:
        report("GPU NVIDIA (nvidia-smi)", "INDETERMINE",
               "nvidia-smi absent du PATH; cela ne prouve pas l'absence de GPU")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        ok, output = run_command([ffmpeg, "-version"], timeout=10)
        valid = ok and output.lower().startswith("ffmpeg version")
        report("FFmpeg", "DISPONIBLE" if valid else "INCOMPATIBLE",
               (output.splitlines() or ["aucune sortie"])[0], required=True)
    else:
        report("FFmpeg", "ABSENT", "executable introuvable dans le PATH", required=True)

    print("\nBilan: {}".format(", ".join("{}={}".format(k, v) for k, v in sorted(counts.items()))))
    print("Composants requis non valides: {}. CUDA et bibliotheques optionnelles non bloquants."
          .format(failures))
    print("Diagnostic sans installation; aucun modele IA charge.")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(sys.argv[2])
    else:
        sys.exit(main())
