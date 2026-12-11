"""Run Parquet questions using either local UAT prompts or Vertex AI prompts.

Set RUN_ENV below. UAT renders the Markdown template locally; production loads
the saved Vertex prompts. The sync CLI option pushes the Markdown prompts first
and then runs the production request flow.
"""

import argparse
import asyncio
import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from google.genai.errors import APIError

from jinja2 import Template
from . import vertex_prompt_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent


PROMPT_COLUMN = "prompt"
PROMPT_FILES = ("pq1.parquet", "pq2.parquet", "pq3.parquet")
REQUEST_TIMEOUT_SECONDS = 10
MAX_RETRIES = 0
# Choose "uat" for the local API-key flow or "prod" for Vertex AI/Cloud Run.
RUN_ENV = os.getenv("RUN_ENV", "prod")


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
for logger_name in ("google_genai.models", "httpx", "httpx2"):
    logging.getLogger(logger_name).setLevel(logging.WARNING)

if RUN_ENV.strip().lower() == "uat":
    load_dotenv(PROJECT_ROOT / "creds.env")


def get_run_env() -> str:
    """Validate and normalize the selected environment."""
    run_env = RUN_ENV.strip().lower()
    if run_env not in {"uat", "prod"}:
        raise ValueError("RUN_ENV must be either 'uat' or 'prod'")
    return run_env


def load_prompt_template() -> tuple[str, Template]:
    """Load the country Markdown document as a local Jinja template for UAT."""
    document = vertex_prompt_manager.load_prompt_document()
    return document.model, Template(document.content)


def create_uat_client() -> genai.Client:
    """Create the Gemini Developer API client using the local UAT key."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is required for UAT; set it in creds.env or the environment"
        )
    return genai.Client(api_key=api_key)


def load_questions() -> list[tuple[str, str]]:
    """Read non-empty prompt values from every configured Parquet file.

    Each item includes its source filename so responses can be traced to input.
    """
    questions = []
    for filename in PROMPT_FILES:
        path = PROJECT_ROOT / "parQ" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {path}")

        frame = pd.read_parquet(path)
        if PROMPT_COLUMN not in frame.columns:
            raise ValueError(
                f"Column {PROMPT_COLUMN!r} not found in parquet file: {path}"
            )

        file_questions = []
        for value in frame[PROMPT_COLUMN].dropna():
            question = str(value).strip()
            if question:
                file_questions.append(question)
        if not file_questions:
            raise ValueError(f"No non-empty prompts found in parquet file: {path}")

        questions.extend((filename, question) for question in file_questions)

    return questions


def load_prompts(template: Template) -> list[tuple[str, str]]:
    """Render the local Markdown template once for each Parquet question."""
    return [
        (source, template.render(pq=question))
        for source, question in load_questions()
    ]


async def generate_response(
    client: genai.Client,
    model: str,
    source: str,
    display_prompt: str,
    contents: str | list[genai_types.Content],
    config: genai_types.GenerateContentConfig | None = None,
) -> tuple[str, str, str] | None:
    """Send one request and return its source, display text, and response.

    The timeout and retry handling applies to both the UAT and Vertex paths.
    """
    max_attempts = MAX_RETRIES + 1
    for attempt in range(1, max_attempts + 1):
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                ),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            failure = f"timed out after {REQUEST_TIMEOUT_SECONDS} seconds"
        except APIError as error:
            failure = f"failed: {error}"
        else:
            if response.text:
                return source, display_prompt, response.text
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
    """Build and execute requests for the selected environment.

    Production creates one request for every Markdown prompt / Parquet-question
    pair. UAT keeps its existing single-template behavior.
    """
    run_env = get_run_env()
    if run_env == "uat":
        # UAT renders the whole template locally and authenticates with its API key.
        model, template = load_prompt_template()
        prompt_requests = [
            (source, model, prompt, prompt, None)
            for source, prompt in load_prompts(template)
        ]
        client = create_uat_client()
    else:
        # Production fetches saved prompts, then substitutes each question at runtime.
        project, location = vertex_prompt_manager.get_vertex_settings()
        questions = load_questions()
        prompt_requests = []
        for prompt_name, model, prompt in vertex_prompt_manager.load_vertex_prompts():
            generation_config = (
                vertex_prompt_manager.build_vertex_generation_config(prompt)
            )
            for source, question in questions:
                prompt_requests.append(
                    (
                        f"{prompt_name} ({source})",
                        model,
                        question,
                        vertex_prompt_manager.assemble_vertex_contents(
                            prompt, question
                        ),
                        generation_config,
                    )
                )
        client = genai.Client(vertexai=True, project=project, location=location)

    try:
        # Run the prepared requests concurrently; always close the async client.
        results = await asyncio.gather(
            *(
                generate_response(
                    client, model, source, display_prompt, contents, generation_config
                )
                for (
                    source,
                    model,
                    display_prompt,
                    contents,
                    generation_config,
                ) in prompt_requests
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
    # Sync pushes or updates each Markdown prompt; main then fetches them and runs
    # the normal production flow in this same invocation.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sync-vertex-prompt",
        action="store_true",
        help="Create or update the Vertex prompt, then run the Parquet questions",
    )
    args = parser.parse_args()
    if args.sync_vertex_prompt:
        if get_run_env() != "prod":
            raise ValueError("Set RUN_ENV='prod' before saving a prompt to Vertex AI")
        vertex_prompt_manager.sync_vertex_prompts()
        asyncio.run(main())
    else:
        asyncio.run(main())
