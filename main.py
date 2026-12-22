import os
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    model = os.getenv("LLM_MODEL", "not-set")
    has_key = bool(os.getenv("LLM_API_KEY"))
    print(f"Starter ready | model={model} | api_key_loaded={has_key}")


if __name__ == "__main__":
    main()