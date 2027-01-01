import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env and try again.")

CANDIDATE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
]

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
HEADERS = {"x-goog-api-key": api_key, "Content-Type": "application/json"}


def main():
    print(f"Testing {len(CANDIDATE_MODELS)} candidate model(s) via Interactions API (12s timeout, no retries):\n", flush=True)
    working = []

    for model in CANDIDATE_MODELS:
        start = time.perf_counter()
        try:
            r = requests.post(
                URL,
                headers=HEADERS,
                json={"model": model, "input": "Reply with just the word OK."},
                timeout=12,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000
            if r.status_code == 200:
                data = r.json()
                text = data.get("output_text") or str(data.get("outputs", ""))[:60]
                text = str(text).strip().replace("\n", " ")
                print(f"[OK]   {model:<24} {elapsed_ms:7.0f} ms  -> {text[:60]}", flush=True)
                working.append((elapsed_ms, model))
            else:
                snippet = r.text.replace("\n", " ")[:110]
                print(f"[FAIL] {model:<24} {elapsed_ms:7.0f} ms  -> HTTP {r.status_code}: {snippet}", flush=True)
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            print(f"[FAIL] {model:<24} {elapsed_ms:7.0f} ms  -> {type(e).__name__}: {str(e)[:90]}", flush=True)

    if working:
        working.sort()
        fastest_ms, fastest_model = working[0]
        print(f"\nWorking models: {len(working)}", flush=True)
        print(f"Fastest responding model: {fastest_model} ({fastest_ms:.0f} ms)", flush=True)
    else:
        print("\nNo candidate model responded successfully.", flush=True)


if __name__ == "__main__":
    main()
