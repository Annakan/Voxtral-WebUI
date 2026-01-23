#!/usr/bin/env python3
"""
Simple entry point to run the Voxtral Transcription API.

Usage:
    python run_api.py [--host HOST] [--port PORT] [--reload]

Examples:
    python run_api.py
    python run_api.py --port 8080
    python run_api.py --host 0.0.0.0 --port 8000 --reload
"""

import argparse
import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Run Voxtral Transcription API")
    parser.add_argument(
        "--host", default="0.0.0.0", help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Port to bind to (default: 8000)"
    )
    parser.add_argument(
        "--reload", action="store_true", help="Enable auto-reload for development"
    )

    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           Voxtral Transcription & Diarization API            ║
╠══════════════════════════════════════════════════════════════╣
║  Swagger UI:  http://{args.host}:{args.port}/docs                       ║
║  ReDoc:       http://{args.host}:{args.port}/redoc                      ║
║  Health:      http://{args.host}:{args.port}/health                     ║
╚══════════════════════════════════════════════════════════════╝
    """)

    uvicorn.run(
        "modules.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
