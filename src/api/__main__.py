"""`python -m src.api` ile yerel FastAPI + Web Arayüzü sunucusunu başlatır."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Hukukta YZ FastAPI + Arayüz Sunucusu")
    parser.add_argument("--host", default="127.0.0.1", help="Dinlenecek adres (varsayılan: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port numarası (varsayılan: 8000)")
    parser.add_argument("--reload", action="store_true", help="Geliştirme modunda otomatik yeniden yükleme")
    args = parser.parse_args()

    uvicorn.run("src.api.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
