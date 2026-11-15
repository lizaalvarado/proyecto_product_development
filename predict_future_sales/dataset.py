"""Carga y limpieza básica del dataset Predict Future Sales (Kaggle)."""

from pathlib import Path

import pandas as pd

from predict_future_sales.config import RAW_DATA_DIR

RAW_FILES = {
    "sales_train": "sales_train.csv",
    "items": "items.csv",
    "item_categories": "item_categories.csv",
    "shops": "shops.csv",
    "test": "test.csv",
}

# Traducción del grupo de categoría (texto antes de " - " en item_category_name)
CATEGORY_GROUP_ES = {
    "PC": "PC (accesorios)",
    "Аксессуары": "Accesorios",
    "Билеты (Цифра)": "Boletos (digital)",
    "Доставка товара": "Envío",
    "Игровые консоли": "Consolas",
    "Игры": "Juegos",
    "Игры Android": "Juegos Android",
    "Игры MAC": "Juegos MAC",
    "Игры PC": "Juegos PC",
    "Карты оплаты": "Tarjetas de pago",
    "Карты оплаты (Кино, Музыка, Игры)": "Tarjetas de pago",
    "Кино": "Cine",
    "Книги": "Libros",
    "Музыка": "Música",
    "Подарки": "Regalos",
    "Программы": "Programas",
    "Служебные": "Servicio",
    "Чистые носители (шпиль)": "Medios vírgenes",
    "Чистые носители (штучные)": "Medios vírgenes",
    "Элементы питания": "Baterías",
}


def load_raw(raw_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Lee los 5 CSV originales de Kaggle y los devuelve en un diccionario."""
    missing = [f for f in RAW_FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Faltan archivos en {raw_dir}: {missing}. "
            "Descárgalos de Kaggle (ver README, sección Dataset)."
        )
    return {name: pd.read_csv(raw_dir / fname) for name, fname in RAW_FILES.items()}


def category_group(category_name: str) -> str:
    """Grupo de categoría en español a partir del nombre ruso de la categoría."""
    group = category_name.split(" - ")[0].strip()
    return CATEGORY_GROUP_ES.get(group, group)
