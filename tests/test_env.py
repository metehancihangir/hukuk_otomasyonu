"""Faz 0 ortam ve kütüphane kurulumu doğrulama testleri."""

import importlib


def test_core_dependencies_importable() -> None:
    """Faz 0 temel bağımlılıklarının kurulmuş olduğunu doğrular."""
    required_modules = [
        "torch",
        "transformers",
        "datasets",
        "seqeval",
        "fastapi",
        "pymupdf",
        "docx",  # python-docx
        "yaml",  # PyYAML
    ]
    for module_name in required_modules:
        module = importlib.import_module(module_name)
        assert module is not None
