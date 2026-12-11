# Gemini prompt runner

`code/caller.py` supports two environments, selected by the `RUN_ENV` constant near
the top of the file. Change it to `"uat"` or `"prod"` before running or
deploying.
Vertex AI prompt creation and retrieval are handled in
`code/vertex_prompt_manager.py`. Each Markdown file in `prompt/` can include a
`prompt_id` in its front matter.

## Execution flow

1. `RUN_ENV` selects the local UAT path or production Vertex AI path.
2. In UAT, `code/caller.py` renders the Markdown template for each Parquet question
   and authenticates with `GEMINI_API_KEY` from `creds.env`.
3. In production, each Markdown file maps to a managed prompt. Sync updates the
   Vertex prompt when `prompt_id` is set, or creates one and writes its new ID
   back to the file when the field is blank.
4. Production fetches each saved prompt and runs every Parquet question against
   each prompt, replacing `{pq}` in a separate per-request copy.
5. The Gen AI client sends each prepared request to the model and logs results.

## UAT

Set `RUN_ENV = "uat"` and keep `GEMINI_API_KEY` in the local `creds.env` file,
then run:

```powershell
python -m code.caller
```

The Markdown template in `prompt/country.md` is rendered locally with each
`prompt` value read from the Parquet files.

## Production on Cloud Run

Run the image as a Cloud Run Job. Its service account must have permission to
use Vertex AI and access the saved prompt. No Gemini API key or `creds.env` is
used in production.

Set `RUN_ENV=prod`, `GOOGLE_CLOUD_PROJECT`, and `GOOGLE_CLOUD_LOCATION` in the
runtime environment. The location defaults to `us-central1`. For each Markdown
template, set `prompt_id` to update an existing Vertex prompt or leave it blank
to create one. Use Application Default Credentials when running the sync
command:

```powershell
python -m code.caller --sync-vertex-prompt
```

The sync command creates or updates every Markdown prompt, writes any newly
created ID back into that file's front matter, then retrieves all prompts and
runs every Parquet question with each prompt.
Run sync from the source workspace before building/deploying to Cloud Run so
new IDs are included in the deployed Markdown files; Cloud Run's local
filesystem is not durable across instances or deployments.

Normal production runs retrieve the IDs from the Markdown front matter and
supply each Parquet question as the `{pq}` variable. After changing a template,
run the sync command again to update its configured prompt.

## Docker

Build the image from the project directory:

```powershell
docker build -t prompt-runner .
```

By default, the container runs the production Vertex AI flow. Supply the
project and location as environment variables and provide Application Default
Credentials at runtime (Cloud Run supplies credentials through its service
account):

```powershell
docker run --rm -e GOOGLE_CLOUD_PROJECT=your-project prompt-runner
```

For UAT, pass the API key as an environment variable; it is not included in the
image:

```powershell
docker run --rm -e RUN_ENV=uat -e GEMINI_API_KEY=your-key prompt-runner
```
