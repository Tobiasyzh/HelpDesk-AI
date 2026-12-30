import argparse

import uvicorn

from enterprise_knowledge_agent.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise Knowledge Agent")
    parser.add_argument("command", nargs="?", default="serve", choices=["serve"])
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    uvicorn.run(
        "enterprise_knowledge_agent.api:app",
        host=settings.host,
        port=settings.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
