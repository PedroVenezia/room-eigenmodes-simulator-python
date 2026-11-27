#!/usr/bin/env bash
# Crea (si hace falta) un entorno virtual de Python e instala las
# dependencias, luego lanza la interfaz grafica del simulador.
#
# Uso:
#   ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "No se encontro python3. Instale Python 3.10+ (por ejemplo: brew install python)." >&2
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "Creando entorno virtual en .venv ..."
    python3 -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip -q
echo "Instalando/actualizando dependencias (puede tardar unos minutos la primera vez)..."
pip install -r requirements.txt -q

echo "Iniciando Room Eigenmodes Simulator..."
python3 main.py
