"""Manage Markdown-backed Vertex AI prompts and runtime variable assembly.

Each Markdown file in ``prompt/`` maps to one Vertex prompt resource through
its ``prompt_id`` front-matter field.
"""

from dataclasses import dataclass
import logging
from copy import deepcopy
from pathlib import Path

import agentplatform
import frontmatter
from google.genai import types as genai_types
from agentplatform import types as vertex_types

import config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_TEMPLATE_PATH = PROJECT_ROOT / "prompt" / "country.md"
PROMPT_DIRECTORY = PROMPT_TEMPLATE_PATH.parent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromptDocument:
    """Validated metadata and body parsed from one Markdown prompt file."""

    path: Path
    model: str
    content: str
    prompt_id: str


def load_prompt_document(path: Path = PROMPT_TEMPLATE_PATH) -> PromptDocument:
    """Read one template and validate its model name and optional prompt ID."""
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")

    post = frontmatter.load(path)
    model = post.metadata.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"Prompt template has no valid model name: {path}")

    raw_prompt_id = post.metadata.get("prompt_id", "")
    if raw_prompt_id is None:
        prompt_id = ""
    elif isinstance(raw_prompt_id, (str, int)) and not isinstance(raw_prompt_id, bool):
        prompt_id = str(raw_prompt_id).strip()
    else:
        raise ValueError(f"Prompt ID must be a string or integer in {path}")

    return PromptDocument(
        path=path,
        model=model.strip(),
        content=post.content,
        prompt_id=prompt_id,
    )


def load_prompt_documents() -> list[PromptDocument]:
    """Discover and parse all Markdown templates in the prompt directory."""
    paths = sorted(PROMPT_DIRECTORY.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No Markdown prompt templates found in {PROMPT_DIRECTORY}")
    return [load_prompt_document(path) for path in paths]


def save_prompt_id(path: Path, prompt_id: str) -> None:
    """Persist a newly created Vertex resource ID in its source template."""
    post = frontmatter.load(path)
    post["prompt_id"] = prompt_id
    path.write_text(frontmatter.dumps(post), encoding="utf-8")


def split_prompt_sections(content: str) -> tuple[str, str]:
    """Split the Markdown body into system instructions and user template."""
    system_marker = "# System Prompt"
    user_marker = "# User Prompt"
    system_section, marker, user_section = content.partition(user_marker)
    if not marker or system_marker not in system_section:
        raise ValueError(
            f"Prompt template must contain {system_marker!r} and {user_marker!r}"
        )

    system_prompt = system_section.split(system_marker, 1)[1].strip()
    user_prompt = user_section.strip()
    if not system_prompt or "{pq}" not in user_prompt:
        raise ValueError(
            "Prompt template must have a system prompt and a user prompt containing {pq}"
        )
    return system_prompt, user_prompt


def build_vertex_prompt(document: PromptDocument) -> vertex_types.Prompt:
    """Convert Markdown sections into the structured object Vertex stores."""
    system_prompt, user_prompt = split_prompt_sections(document.content)
    return vertex_types.Prompt(
        prompt_data=vertex_types.PromptData(
            contents=[
                genai_types.Content(
                    parts=[genai_types.Part(text=user_prompt)]
                )
            ],
            system_instruction=genai_types.Content(
                parts=[genai_types.Part(text=system_prompt)]
            ),
            variables=[{"pq": genai_types.Part(text="")}],
            model=document.model,
        )
    )


def get_vertex_settings() -> tuple[str, str]:
    """Return the configured project and location, failing if either is invalid."""
    project = config.GOOGLE_CLOUD_PROJECT.strip()
    if not project:
        raise ValueError("Set GOOGLE_CLOUD_PROJECT in config.py for production use")
    location = config.GOOGLE_CLOUD_LOCATION.strip()
    if not location:
        raise ValueError("Set GOOGLE_CLOUD_LOCATION in config.py")
    return project, location


def sync_vertex_prompts() -> None:
    """Create missing prompt resources or update resources with existing IDs.

    Newly created IDs are written back to their Markdown files so later runs
    update the same resources instead of creating duplicates.
    """
    project, location = get_vertex_settings()
    prompt_client = agentplatform.Client(project=project, location=location)
    for document in load_prompt_documents():
        prompt = build_vertex_prompt(document)
        # A non-empty front-matter ID identifies the resource to update.
        if document.prompt_id:
            prompt_resource = prompt_client.prompts.update(
                prompt_id=document.prompt_id,
                prompt=prompt,
            )
            action = "Updated"
        else:
            prompt_resource = prompt_client.prompts.create(prompt=prompt)
            action = "Created"

        saved_prompt_id = prompt_resource.prompt_id
        if not saved_prompt_id:
            raise RuntimeError(
                f"Vertex AI did not return a prompt ID for {document.path.name}"
            )
        if not document.prompt_id:
            # Keep the new resource ID with its template for subsequent runs.
            save_prompt_id(document.path, saved_prompt_id)

        logger.info(
            "%s Vertex AI prompt %s with ID %s",
            action,
            document.path.name,
            saved_prompt_id,
        )


def load_vertex_prompts() -> list[tuple[str, str, vertex_types.Prompt]]:
    """Fetch every prompt resource referenced by the local Markdown files."""
    project, location = get_vertex_settings()
    prompt_client = agentplatform.Client(project=project, location=location)
    prompts = []
    for document in load_prompt_documents():
        if not document.prompt_id:
            raise ValueError(
                f"Prompt ID is blank in {document.path}; run --sync-vertex-prompt first"
            )
        # The file-to-ID mapping lets each template use its own saved prompt.
        prompt = prompt_client.prompts.get(prompt_id=document.prompt_id)
        prompt_data = prompt.prompt_data
        if prompt_data is None or not prompt_data.model:
            raise ValueError(
                f"Vertex prompt {document.prompt_id!r} has no model configured"
            )
        prompts.append((document.path.name, prompt_data.model, prompt))
    return prompts


def assemble_vertex_contents(
    prompt: vertex_types.Prompt, question: str
) -> list[genai_types.Content]:
    """Substitute one question for ``{pq}`` without changing the saved prompt.

    Each Parquet question gets a deep copy so concurrent requests cannot
    overwrite one another's variable values.
    """
    if (
        prompt.prompt_data is None
        or not prompt.prompt_data.variables
        or not prompt.prompt_data.contents
    ):
        raise ValueError("Vertex prompt must define a {pq} variable")
    if not any("pq" in variables for variables in prompt.prompt_data.variables):
        raise ValueError("Vertex prompt must define a {pq} variable")
    if not any(
        part.text and "{pq}" in part.text
        for content in prompt.prompt_data.contents
        for part in content.parts or []
    ):
        raise ValueError("Vertex prompt contents must include the {pq} placeholder")

    request_prompt = deepcopy(prompt)
    if request_prompt.prompt_data is None:
        raise ValueError("Vertex prompt has no prompt data")
    request_prompt.prompt_data.variables = [
        {"pq": genai_types.Part(text=question)}
    ]
    # The SDK applies the variable mapping and returns generate_content input.
    return request_prompt.assemble_contents()


def build_vertex_generation_config(
    prompt: vertex_types.Prompt,
) -> genai_types.GenerateContentConfig:
    """Prepare model settings, including the separately stored system prompt."""
    prompt_data = prompt.prompt_data
    if prompt_data is None or prompt_data.system_instruction is None:
        raise ValueError("Vertex prompt has no system instruction")

    config_values = (
        prompt_data.generation_config.model_dump(exclude_none=True)
        if prompt_data.generation_config is not None
        else {}
    )
    config_values["system_instruction"] = prompt_data.system_instruction
    return genai_types.GenerateContentConfig(**config_values)
