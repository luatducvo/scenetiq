import contextlib
import getpass
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

MODES = ("backend", "evaluation")
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{}"
)
CLOUDFLARED_ARCH = {"x86_64": "amd64", "aarch64": "arm64"}


@dataclass(frozen=True)
class Params:
    MODE: str
    REPO: Path
    WORK_DIR: Path
    PORT: int
    CONFIG: dict
    RESET_DATA: bool
    BUNDLE: str | None
    RESULTS: str | None
    RUNS: list[str]
    DRIVE: Path
    SEARCH_ROOTS: list[Path]
    SEARCH_DEPTH: int


def read_params(values: dict) -> Params:
    names = list(Params.__dataclass_fields__)
    missing = [name for name in names if name not in values]
    if missing:
        raise RuntimeError(
            f"the parameters cell lacks {missing}: "
            "open notebooks/gpu_server.ipynb again from GitHub"
        )
    params = Params(**{name: values[name] for name in names})
    if params.MODE not in MODES:
        raise ValueError(f"MODE must be one of {MODES}, got {params.MODE!r}")
    return params


def check_machine() -> None:
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError(f"SceneTIQ needs Python 3.13, this kernel runs {sys.version}")
    if shutil.which("nvidia-smi") is None or subprocess.run(["nvidia-smi"]).returncode != 0:
        raise RuntimeError("no NVIDIA GPU is visible to this runtime")
    print(f"machine ok: Python {platform.python_version()}, GPU visible")


def check_config(p: Params) -> None:
    config_check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from scenetiq.config import Settings; "
            "Settings.from_overrides('', json.loads(sys.argv[1]))",
            json.dumps(p.CONFIG),
        ],
        env=dict(os.environ, PYTHONPATH=str(p.REPO / "src")),
        capture_output=True,
        text=True,
    )
    if config_check.returncode != 0:
        raise RuntimeError(f"CONFIG rejected:\n{config_check.stderr}")
    print("CONFIG ok")


def installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name).partition("+")[0]
    except importlib.metadata.PackageNotFoundError:
        return None


def install(p: Params) -> None:
    repo = p.REPO
    if shutil.which("uv") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv = [sys.executable, "-m", "uv"]
    else:
        uv = ["uv"]

    lock = tomllib.loads((repo / "uv.lock").read_text())["package"]
    locked = {p["name"]: p["version"] for p in lock}
    torch_requires = {
        d["name"] for p in lock if p["name"] == "torch" for d in p.get("dependencies", [])
    }
    torch_family = sorted(
        name
        for name in locked
        if name in ("torch", "torchvision", "triton")
        or name.startswith(("nvidia-", "cuda-"))
        or name in torch_requires
    )
    install_env = dict(os.environ, SAM2_BUILD_CUDA="0", UV_NO_PROGRESS="1")
    pip_install = [*uv, "pip", "install", "--python", sys.executable]
    if installed_version("torch") is None:
        torch_pins = [f"{name}=={locked[name]}" for name in ("torch", "torchvision")]
        subprocess.run([*pip_install, *torch_pins], check=True, env=install_env)

    install_dir = p.WORK_DIR / "scenetiq-install"
    install_dir.mkdir(exist_ok=True)
    stamp_file = install_dir / "installed.json"
    stamp = {
        "uv.lock": hashlib.sha256((repo / "uv.lock").read_bytes()).hexdigest(),
        "pyproject.toml": hashlib.sha256((repo / "pyproject.toml").read_bytes()).hexdigest(),
        "torch": installed_version("torch"),
        "torchvision": installed_version("torchvision"),
        "python": sys.executable,
    }
    if stamp_file.exists() and json.loads(stamp_file.read_text()) == stamp:
        install_note = "dependencies unchanged, skipped"
    else:
        requirements = install_dir / "requirements.txt"
        constraints = install_dir / "constraints.txt"
        held = {name: stamp[name] for name in ("torch", "torchvision")}
        constraints.write_text("".join(f"{name}=={v}\n" for name, v in held.items() if v))
        export = [
            *uv,
            "export",
            "--project",
            str(repo),
            "--frozen",
            "--extra",
            "gpu",
            "--no-hashes",
        ]
        export += ["--no-emit-project", "--output-file", str(requirements)]
        for name in torch_family:
            export += ["--no-emit-package", name]
        subprocess.run(export, check=True, env=install_env)
        subprocess.run(
            [
                *pip_install,
                "-e",
                str(repo),
                "--no-build-isolation-package",
                "sam-2",
                "-r",
                str(requirements),
                "-c",
                str(constraints),
            ],
            check=True,
            env=install_env,
        )
        stamp_file.write_text(json.dumps(stamp))
        install_note = "installed"
    print(f"install ok: {install_note}")


def colab_secret(name: str) -> str | None:
    from google.colab import userdata

    return userdata.get(name)


def kaggle_secret(name: str) -> str | None:
    from kaggle_secrets import UserSecretsClient

    return UserSecretsClient().get_secret(name)


def secret(name: str) -> str:
    value = os.environ.get(name)
    for lookup in (colab_secret, kaggle_secret):
        if value:
            break
        try:
            value = lookup(name)
        except Exception:
            value = None
    return value or getpass.getpass(f"{name}: ")


def tail(path: Path, lines: int = 30) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def alive(pid_file: Path) -> bool:
    if not pid_file.exists():
        return False
    try:
        os.kill(int(pid_file.read_text()), 0)
    except (ProcessLookupError, ValueError, OSError):
        return False
    return True


def stop_backend(p: Params) -> None:
    pid_file = p.WORK_DIR / "server.pid"
    if alive(pid_file):
        pid = int(pid_file.read_text())
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
            for _ in range(150):
                time.sleep(0.1)
                os.kill(pid, 0)
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        print("backend stopped")
    pid_file.unlink(missing_ok=True)


def wait_until_ready(p: Params, server: subprocess.Popen, token: str, timeout: int = 600) -> None:
    server_out = p.WORK_DIR / "server.out"
    request = urllib.request.Request(
        f"http://127.0.0.1:{p.PORT}/health", headers={"Authorization": f"Bearer {token}"}
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"backend exited with {server.returncode}:\n{tail(server_out)}")
        with (
            contextlib.suppress(urllib.error.URLError, ConnectionError, TimeoutError),
            urllib.request.urlopen(request, timeout=5) as response,
        ):
            if response.status == 200:
                return
        time.sleep(1)
    raise TimeoutError(f"backend not ready after {timeout}s:\n{tail(server_out)}")


def vlm_secrets(p: Params) -> dict[str, str]:
    if p.CONFIG.get("vlm_backend") != "openrouter":
        return {}
    return {"OPENROUTER_API_KEY": secret("OPENROUTER_API_KEY")}


def start_backend(p: Params) -> subprocess.Popen:
    stop_backend(p)
    log_file = p.WORK_DIR / "logs" / "scenetiq.log"
    if p.RESET_DATA:
        shutil.rmtree(p.CONFIG["storage_root"], ignore_errors=True)
        shutil.rmtree(log_file.parent, ignore_errors=True)
    token = secret("SCENETIQ_TOKEN")
    server_env = dict(
        os.environ,
        SCENETIQ_TOKEN=token,
        SCENETIQ_CONFIG=json.dumps(p.CONFIG),
        TQDM_DISABLE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        **vlm_secrets(p),
    )
    with (p.WORK_DIR / "server.out").open("w") as server_out:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "--factory",
                "scenetiq.main:build_app",
                "--host",
                "127.0.0.1",
                "--port",
                str(p.PORT),
            ],
            cwd=p.WORK_DIR,
            env=server_env,
            stdout=server_out,
            stderr=subprocess.STDOUT,
        )
    (p.WORK_DIR / "server.pid").write_text(str(server.pid))
    wait_until_ready(p, server, token)
    print(f"backend ready on port {p.PORT}" + (", data reset" if p.RESET_DATA else ""))
    return server


def start_tunnel(p: Params) -> None:
    pid_file = p.WORK_DIR / "tunnel.pid"
    if alive(pid_file):
        print("tunnel running: kept")
        return
    cloudflared = shutil.which("cloudflared")
    if cloudflared is None:
        local = p.WORK_DIR / "bin" / "cloudflared"
        if not local.exists():
            local.parent.mkdir(exist_ok=True)
            arch = CLOUDFLARED_ARCH[platform.machine()]
            urllib.request.urlretrieve(CLOUDFLARED_URL.format(arch), local)
            local.chmod(0o755)
        cloudflared = str(local)
    tunnel = subprocess.Popen(
        [cloudflared, "tunnel", "--no-autoupdate", "run"],
        env=dict(os.environ, TUNNEL_TOKEN=secret("CLOUDFLARE_TUNNEL_TOKEN")),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pid_file.write_text(str(tunnel.pid))
    time.sleep(5)
    if tunnel.poll() is not None:
        raise RuntimeError(
            f"cloudflared exited with {tunnel.returncode}; check CLOUDFLARE_TUNNEL_TOKEN"
        )
    print("tunnel running: started")


def show(line: str) -> None:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        print(line, end="")
        return
    job = record.get("job_id")
    prefix = f"[{job[:8]}] " if job else ""
    print(f"{record['time'][11:19]} {record['level']:<8} {prefix}{record['message']}")
    if "exception" in record:
        print(record["exception"], end="")


def follow_log(p: Params, server: subprocess.Popen) -> None:
    log_file = p.WORK_DIR / "logs" / "scenetiq.log"
    position = 0
    try:
        while True:
            if log_file.exists():
                if log_file.stat().st_size < position:
                    position = 0
                with log_file.open(encoding="utf-8") as log:
                    log.seek(position)
                    while (line := log.readline()).endswith("\n"):
                        show(line)
                        position = log.tell()
            if server.poll() is not None:
                out = tail(p.WORK_DIR / "server.out")
                raise RuntimeError(f"backend exited with {server.returncode}:\n{out}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("stopped following the log; the backend keeps running")


def mount_drive(p: Params) -> bool:
    try:
        from google.colab import drive
    except ImportError:
        return False
    if not p.DRIVE.exists():
        drive.mount(str(p.DRIVE.parent))
    return p.DRIVE.exists()


def shallow(p: Params, root: Path, name: str) -> list[Path]:
    found = []
    for depth in range(p.SEARCH_DEPTH):
        found += sorted(root.glob("/".join(["*"] * depth + [name])))
    return found


def unpacked(p: Params, archive: Path) -> list[Path]:
    target = p.WORK_DIR / "scannetpp-bundle" / archive.stem
    done = target / ".unpacked"
    if not done.exists():
        with zipfile.ZipFile(archive) as bundle_zip:
            for member in bundle_zip.infolist():
                parts = Path(member.filename.replace("\\", "/")).parts
                if member.is_dir() or not parts or ".." in parts or parts[0] in ("/", ""):
                    continue
                path = target.joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle_zip.open(member) as source, path.open("wb") as copy:
                    shutil.copyfileobj(source, copy)
        done.touch()
    return shallow(p, target, "manifest.json")


def find_bundle(p: Params) -> Path:
    if p.BUNDLE is not None:
        given = Path(p.BUNDLE)
        if given.suffix == ".zip":
            manifests = unpacked(p, given)
        else:
            manifests = shallow(p, given, "manifest.json")
    else:
        roots = [root for root in dict.fromkeys(p.SEARCH_ROOTS) if root.exists()]
        manifests = list(
            dict.fromkeys(m.resolve() for root in roots for m in shallow(p, root, "manifest.json"))
        )
        if not manifests:
            archives = list(
                dict.fromkeys(
                    a.resolve() for root in roots for a in shallow(p, root, "bundle*.zip")
                )
            )
            if len(archives) > 1:
                raise RuntimeError(f"several bundles: {[str(a) for a in archives]}; set BUNDLE")
            manifests = unpacked(p, archives[0]) if archives else []
        elif len(manifests) > 1:
            raise RuntimeError(f"several bundles: {[str(m.parent) for m in manifests]}; set BUNDLE")
    if not manifests:
        searched = p.BUNDLE or ", ".join(str(r) for r in p.SEARCH_ROOTS)
        raise RuntimeError(
            f"no prepared bundle (manifest.json or bundle*.zip) under {searched}; upload "
            "a bundle zip to Google Drive or a Kaggle dataset, or set BUNDLE"
        )
    return manifests[0].parent


def run_evaluation(p: Params) -> None:
    stop_backend(p)
    on_drive = mount_drive(p)
    bundle = find_bundle(p)
    if p.RESULTS is None:
        manifest = json.loads((bundle / "manifest.json").read_text())
        benchmark = manifest.get("benchmark", "scannetpp")
        results = (p.DRIVE / "scenetiq" if on_drive else p.WORK_DIR) / f"{benchmark}-results"
    else:
        results = Path(p.RESULTS)
    print(f"evaluating {bundle} into {results}")
    env = dict(os.environ, TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", **vlm_secrets(p))
    script = p.REPO / "scripts" / "scannetpp_eval" / "run_gpu.py"
    command = [sys.executable, str(script), "--bundle", str(bundle), "--out", str(results)]
    command += ["--vlm", p.CONFIG.get("vlm_backend", "local")]
    subprocess.run([*command, "--runs", *p.RUNS], check=True, env=env)
    archive = shutil.make_archive(str(p.WORK_DIR / results.name), "zip", results)
    print(f"evaluation ok: {results}, archive {archive}")


def main(values: dict) -> None:
    p = read_params(values)
    check_machine()
    check_config(p)
    install(p)
    if p.MODE == "evaluation":
        run_evaluation(p)
        return
    server = start_backend(p)
    start_tunnel(p)
    follow_log(p, server)
