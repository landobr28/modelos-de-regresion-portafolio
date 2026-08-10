"""Descarga replicable de los datasets utilizados en los 5 ejercicios.

Uso:
    python scripts/descargar_datos.py

Requisitos:
    * Credenciales de Kaggle configuradas:
        - Opcion A (recomendada): token de acceso en ~/.kaggle/access_token
          (Kaggle -> Settings -> API -> Create New Token) o variable de
          entorno KAGGLE_API_TOKEN.
        - Opcion B (mitigacion): si la descarga por API falla, descargar los
          archivos desde el navegador y colocarlos en data/raw/<carpeta>/.

Cada dataset queda en data/raw/<carpeta>/ (se aceptan .zip o archivos
planos .csv/.data).
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"

DATASETS = {
    # slug de Kaggle -> carpeta destino en data/raw
    "ericpierce/austinhousingprices": "casas_austin",
    "uciml/german-credit": "credito",
    "litvinenko630/insurance-claims": "seguros",
    "gsutters/economic-freedom": "libertad",
}

# El dataset "ronitf/heart-disease-uci" de la tarea fue retirado de Kaggle; se usa el
# archivo canonico de la UCI (Heart Disease Data Set, Cleveland), que es su fuente original.
UCI_HEART_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"


def descargar_heart_uci(destino: Path) -> bool:
    """Descarga el Heart Disease Data Set de la UCI y construye data/raw/heart/heart_uci.csv
    (297 filas x 14 columnas; se descartan los registros con valores '?')."""
    import io
    import urllib.request

    objetivo = destino / "heart_uci.csv"
    if objetivo.exists():
        print("  ya existen los datos de corazon (heart_uci.csv).")
        return True
    try:
        req = urllib.request.Request(UCI_HEART_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            data = r.read()
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] error descargando UCI heart: {exc}")
        return False
    with zipfile.ZipFile(io.BytesIO(data)) as zz:
        zz.extract("processed.cleveland.data", destino)

    import pandas as pd  # noqa: PLC0415

    nombres = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
               "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
    raw = pd.read_csv(destino / "processed.cleveland.data", sep=",", header=None)
    raw.columns = nombres
    raw = raw.replace("?", pd.NA).dropna().astype(float)
    raw["target"] = (raw["target"] > 0).astype(int)
    raw.to_csv(objetivo, index=False)
    print(f"  [OK] heart_uci.csv con {len(raw)} observaciones.")
    return True


def descargar_kaggle(dataset: str, destino: Path) -> bool:
    """Descarga con la API de Kaggle (kaggle CLI) y descomprime en `destino`."""
    try:
        import kaggle
    except ImportError as exc:
        print(f"  [skip] 'kaggle' no instalado: {exc}")
        return False

    prev = destino
    try:
        import os

        kwargs = {
            "dataset": dataset,
            "path": str(destino),
            "quiet": False,
            "unzip": False,
        }
        if os.environ.get("KAGGLE_API_TOKEN"):
            kwargs["path"] = str(destino)
        kaggle.api.dataset_download_files(**kwargs)
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] error al descargar {dataset}: {exc}")
        return False

    # Descomprimir cualquier .zip descargado
    for archivo in destino.glob("*.zip"):
        with zipfile.ZipFile(archivo) as zz:
            zz.extractall(destino)
        archivo.unlink()
    _ = prev
    return True


def _archivos_utilizables(carpeta: Path) -> list[Path]:
    ext = {".csv", ".txt", ".data", ".dat", ".tar", ".gz"}
    return [p for p in carpeta.iterdir() if p.is_file() and p.suffix in ext]


def _hay_datos(carpeta: Path) -> bool:
    return any(_archivos_utilizables(carpeta)) or any(carpeta.glob("*.zip"))


def main() -> None:
    print("Descarga de datasets para el portafolio de modelos de regresion")
    print("=" * 72)
    RAW.mkdir(parents=True, exist_ok=True)
    ok: list[tuple[str, str]] = []
    faltantes: list[str] = []

    for dataset, carpeta in DATASETS.items():
        destino = RAW / carpeta
        destino.mkdir(parents=True, exist_ok=True)
        print(f"\n[{dataset}] -> data/raw/{carpeta}/")
        if _hay_datos(destino):
            print("  ya existen datos locales, no se vuelve a descargar.")
            ok.append((dataset, carpeta))
            continue
        if descargar_kaggle(dataset, destino) and _hay_datos(destino):
            ok.append((dataset, carpeta))
        else:
            faltantes.append(dataset)
            print("  ...")

    print("\n[UCI] heart-disease (Heart Disease Data Set, Cleveland) -> data/raw/heart/")
    destino_heart = RAW / "heart"
    destino_heart.mkdir(parents=True, exist_ok=True)
    if descargar_heart_uci(destino_heart):
        ok.append(("UCI/heart-disease-uci", "heart"))

    print()
    print("=" * 72)
    print(f"Listos: {len(ok)}/{len(DATASETS) + 1} (5 datasets de la tarea)")
    for dataset, carpeta in ok:
        print(f"  [OK] {dataset} -> data/raw/{carpeta}/")
    if faltantes:
        print("\nDatasets pendientes (descargar manualmente desde el navegador):")
        for dataset in faltantes:
            print(f"  - https://www.kaggle.com/datasets/{dataset}")
        print("\nColocar los archivos en data/raw/<carpeta>/ correspondiente.")
    return None


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
