"""Export of the computed frequency table to plain text / CSV."""
from __future__ import annotations

from .solver import SolveResult


def export_table_txt(result: SolveResult, output_path: str) -> str:
    """Export the mode table as a simple tab-separated .txt file."""
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("Modo\tFrecuencia (Hz)\n")
        for mode in result.modes:
            fh.write(f"{mode.index}\t{mode.frequency_hz:.2f}\n")
    return output_path
