"""List the model IDs your API keys can use, to pick exact --generator names.

    python scripts/list_api_models.py
    python scripts/list_api_models.py --filter flash

Reads keys from the environment or the git-ignored .env file. Prints model
IDs only - never the keys.
"""
import argparse

from detector.generators import KEY_ENV, load_dotenv


def list_anthropic():
    import anthropic
    return [m.id for m in anthropic.Anthropic().models.list()]


def list_openai():
    import openai
    return sorted(m.id for m in openai.OpenAI().models.list())


def list_gemini():
    from google import genai
    client = genai.Client()   # keep a reference: the pager needs the client open while iterating
    return sorted(m.name.removeprefix("models/") for m in client.models.list()
                  if "generateContent" in (m.supported_actions or []))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", default="", help="only show IDs containing this text")
    args = ap.parse_args()
    load_dotenv()

    import os
    for provider, fn in (("anthropic", list_anthropic), ("openai", list_openai), ("gemini", list_gemini)):
        if not os.environ.get(KEY_ENV[provider]):
            print(f"\n{provider}: {KEY_ENV[provider]} not set - skipped")
            continue
        try:
            ids = [i for i in fn() if args.filter.lower() in i.lower()]
        except Exception as e:
            print(f"\n{provider}: ERROR {type(e).__name__}: {str(e)[:200]}")
            continue
        print(f"\n{provider} ({len(ids)} models) - use as --generator {provider}:<id>")
        for i in ids:
            print(f"  {i}")


if __name__ == "__main__":
    main()
