"""Leitura de bases de documentos em JSON."""

import json

import pandas as pd

from clusterizacao import validate_documents


def load_documents(source) -> pd.DataFrame:
    """Le e valida uma lista JSON de objetos."""
    records = json.load(source)
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError("O JSON deve conter uma lista de objetos.")
    return validate_documents(pd.DataFrame(records))
