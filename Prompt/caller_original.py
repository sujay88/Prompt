import os
from google import genai
from dotenv import load_dotenv
from pathlib import Path

# Load variables from the .env file into the environment
load_dotenv(Path(__file__).with_name("creds.env"))

# Initialize the client with your API key
client = genai.Client()

# Send a prompt to Gemini 4 Hydrogen
response = client.models.generate_content(
    model="gemini-4-hydrogen",
    contents="Explain prompt engineering in three simple bullet points."
)

# Display the answer
print(response.text)
