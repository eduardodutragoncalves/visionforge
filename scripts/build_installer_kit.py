"""Package the portable launchers for a published VisionForge commit."""
import argparse
import hashlib
import re
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "eduardodutragoncalves/visionforge"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit", help="Full published commit SHA")
    parser.add_argument("output", type=Path, help="Output ZIP file")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("commit must be a full lowercase Git SHA")
    with urllib.request.urlopen(f"https://codeload.github.com/{REPO}/zip/{args.commit}", timeout=45) as response:
        archive = response.read(150 * 1024 * 1024 + 1)
    if len(archive) > 150 * 1024 * 1024:
        parser.error("source archive is too large")
    checksum = hashlib.sha256(archive).hexdigest()
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as kit:
        for name in ("install-linux.sh", "install-macos.sh", "install-windows.bat", "install-windows.ps1"):
            kit.write(ROOT / name, name)
        kit.write(ROOT / "scripts/bootstrap_visionforge.py", "scripts/install_visionforge.py")
        kit.writestr("visionforge-release.txt", f"{args.commit}\n{checksum}\n")
        kit.writestr("LEIA-ME.txt", """VISIONFORGE — Instalador sem Git

Extraia este ZIP inteiro. Não precisa clonar nem baixar o projeto manualmente.
Pré-requisito: Python 3.10+ de 64 bits com venv (recomendado: Python 3.12).
Ubuntu/Debian: se necessário, instale python3 e python3-venv pelo gerenciador
do sistema depois de reparar eventuais erros do APT.
Windows/macOS: https://www.python.org/downloads/

Windows: execute install-windows.bat.
Linux: no terminal, entre na pasta extraída e rode bash ./install-linux.sh
macOS: no terminal, entre na pasta extraída e rode bash ./install-macos.sh

O kit baixa a revisão exata do VisionForge no GitHub para a pasta VisionForge
dentro da sua pasta pessoal e verifica o SHA-256. Não precisa de Node/npm
global. As dependências ficam na instalação, sem alterações no APT ou no PATH
global. É necessário internet e espaço em disco para Node/Electron/Python.
Se a pasta de destino já existir e não for desta revisão, nada é sobrescrito.

Opções no terminal: --check (não baixa nem instala), --setup-only (não abre
o app), --cpu (PyTorch sem CUDA) e --dest CAMINHO (escolhe outra pasta). Não rode como administrador/root.
""")
    print(args.output)


if __name__ == "__main__":
    main()
