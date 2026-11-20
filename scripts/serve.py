"""Run the detector API for the Chrome extension.

    python scripts/serve.py --model runs/round3/model
    python scripts/serve.py --model runs/round3/model --device cpu --port 8000

Open http://127.0.0.1:8000/docs to try it. Set DETECTOR_API_KEY in .env to require
an X-API-Key header (do this before exposing the server beyond your own machine).
See src/detector/server.py for the request/response format.
"""
import argparse

import uvicorn

from detector.generators import load_dotenv
from detector.server import create_app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/round3/model")
    ap.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only behind HTTPS and an API key")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    load_dotenv()
    detector = None
    if args.device:
        from detector.inference import Detector
        detector = Detector(args.model, device=args.device)
    uvicorn.run(create_app(detector=detector, model_dir=args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
