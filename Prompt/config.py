"""Google Cloud settings used by the production Vertex AI flow."""

import os

# Set these environment variables for the Google Cloud project and Vertex AI region.
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "declearn1990")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
