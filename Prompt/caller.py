import asyncio
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

import frontmatter
from jinja2 import Template


PROMPT_COLUMN = "prompt"
PROMPT_FILES = ("pq1.parquet", "pq2.parquet", "pq3.parquet")
PROMPT_TEMPLATE_PATH = Path(__file__).parent / "prompt" / "country.md"
REQUEST_TIMEOUT_SECONDS = 10
MAX_RETRIES = 0

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
for logger_name in ("google_genai.models", "httpx", "httpx2"):
    logging.getLogger(logger_name).setLevel(logging.WARNING)

load_dotenv(Path(__file__).with_name("creds.env"))


def load_prompt_template() -> tuple[str, Template]:
    if not PROMPT_TEMPLATE_PATH.is_file():
        raise FileNotFoundError(f"Prompt template not found: {PROMPT_TEMPLATE_PATH}")

    post = frontmatter.load(PROMPT_TEMPLATE_PATH)
    model = post.metadata.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"Prompt template has no valid model name: {PROMPT_TEMPLATE_PATH}")

    return model.strip(), Template(post.content)


def load_prompts(template: Template) -> list[tuple[str, str]]:
    prompts = []
    for filename in PROMPT_FILES:
        path = Path(__file__).parent / "parQ" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {path}")

        frame = pd.read_parquet(path)
        if PROMPT_COLUMN not in frame.columns:
            raise ValueError(
                f"Column {PROMPT_COLUMN!r} not found in parquet file: {path}"
            )

        file_prompts = []
        for value in frame[PROMPT_COLUMN].dropna():
            prompt = str(value).strip()
            if prompt:
                file_prompts.append(template.render(pq=prompt))
        if not file_prompts:
            raise ValueError(f"No non-empty prompts found in parquet file: {path}")

        prompts.extend((filename, prompt) for prompt in file_prompts)

    return prompts


async def generate_response(
    client: genai.Client, model: str, source: str, prompt: str
) -> tuple[str, str, str] | None:
    max_attempts = MAX_RETRIES + 1
    for attempt in range(1, max_attempts + 1):
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model,
                    contents=prompt,
                ),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            failure = f"timed out after {REQUEST_TIMEOUT_SECONDS} seconds"
        except APIError as error:
            failure = f"failed: {error}"
        else:
            if response.text:
                return source, prompt, response.text
            failure = "returned an empty response"

        if attempt < max_attempts:
            logger.warning(
                "Gemini request %s for %s (attempt %s/%s); retrying",
                failure,
                source,
                attempt,
                max_attempts,
            )
        else:
            logger.error(
                "Gemini request %s for %s after %s attempts",
                failure,
                source,
                max_attempts,
            )

    return None


async def main() -> None:
    model, template = load_prompt_template()
    prompts = load_prompts(template)
    client = genai.Client()
    try:
        results = await asyncio.gather(
            *(
                generate_response(client, model, source, prompt)
                for source, prompt in prompts
            )
        )
    finally:
        await client.aio.aclose()

    for result in results:
        if result is None:
            continue
        source, prompt, answer = result
        logger.info("Response from %s for prompt %r:\n%s", source, prompt, answer)


if __name__ == "__main__":
    asyncio.run(main())
