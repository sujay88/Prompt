import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, sentinel

import frontmatter
from code import vertex_prompt_manager as prompt_manager


class PromptConfigurationTests(unittest.TestCase):
    def test_splits_markdown_system_and_user_prompts(self):
        system_prompt, user_prompt = prompt_manager.split_prompt_sections(
            "# System Prompt\nInstructions.\n\n# User Prompt\n{pq}?"
        )

        self.assertEqual(system_prompt, "Instructions.")
        self.assertEqual(user_prompt, "{pq}?")

    def test_vertex_prompt_fills_parquet_question_variable(self):
        document = prompt_manager.PromptDocument(
            path=Path("country.md"),
            model="test-model",
            content="# System Prompt\nInstructions.\n\n# User Prompt\n{pq}?",
            prompt_id="",
        )
        with patch.object(
            prompt_manager,
            "load_prompt_document",
            return_value=document,
        ):
            prompt = prompt_manager.build_vertex_prompt(document)

        contents = prompt_manager.assemble_vertex_contents(prompt, "Japan")
        rendered_text = "\n".join(
            part.text
            for content in contents
            for part in content.parts
            if part.text
        )

        self.assertIn("Japan?", rendered_text)
        self.assertNotIn("{pq}", rendered_text)
        self.assertIn(
            "Instructions.",
            prompt_manager.build_vertex_generation_config(
                prompt
            ).system_instruction.parts[0].text,
        )
        self.assertEqual(prompt.prompt_data.variables[0]["pq"].text, "")

    def test_vertex_prompt_rejects_missing_question_placeholder(self):
        document = prompt_manager.PromptDocument(
            path=Path("country.md"),
            model="test-model",
            content="# System Prompt\nInstructions.\n\n# User Prompt\n{pq}?",
            prompt_id="",
        )
        prompt = prompt_manager.build_vertex_prompt(document)
        prompt.prompt_data.contents[0].parts[0].text = "Static prompt"

        with self.assertRaisesRegex(ValueError, "must include the \\{pq\\} placeholder"):
            prompt_manager.assemble_vertex_contents(prompt, "Japan")

    def test_sync_updates_prompt_id_from_markdown(self):
        document = prompt_manager.PromptDocument(
            path=Path("country.md"),
            model="test-model",
            content="# System Prompt\nInstructions.\n\n# User Prompt\n{pq}?",
            prompt_id="existing-id",
        )
        with (
            patch.object(
                prompt_manager,
                "get_vertex_settings",
                return_value=("project", "location"),
            ),
            patch.object(
                prompt_manager,
                "load_prompt_documents",
                return_value=[document],
            ),
            patch.object(
                prompt_manager, "build_vertex_prompt", return_value=sentinel.prompt
            ),
            patch.object(prompt_manager.agentplatform, "Client") as client_class,
        ):
            client_class.return_value.prompts.update.return_value.prompt_id = (
                "existing-id"
            )

            prompt_manager.sync_vertex_prompts()

        client_class.return_value.prompts.update.assert_called_once_with(
            prompt_id="existing-id",
            prompt=sentinel.prompt,
        )
        client_class.return_value.prompts.create.assert_not_called()

    def test_sync_creates_prompt_and_saves_id_to_markdown_when_blank(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "country.md"
            path.write_text(
                "---\nmodel: test-model\nprompt_id: \"\"\n---\n"
                "# System Prompt\nInstructions.\n\n# User Prompt\n{pq}?\n",
                encoding="utf-8",
            )
            document = prompt_manager.PromptDocument(
                path=path,
                model="test-model",
                content="# System Prompt\nInstructions.\n\n# User Prompt\n{pq}?",
                prompt_id="",
            )
            with (
                patch.object(
                    prompt_manager,
                    "get_vertex_settings",
                    return_value=("project", "location"),
                ),
                patch.object(
                    prompt_manager,
                    "load_prompt_documents",
                    return_value=[document],
                ),
                patch.object(
                    prompt_manager, "build_vertex_prompt", return_value=sentinel.prompt
                ),
                patch.object(prompt_manager.agentplatform, "Client") as client_class,
            ):
                client_class.return_value.prompts.create.return_value.prompt_id = (
                    "new-id"
                )

                prompt_manager.sync_vertex_prompts()

            saved_document = frontmatter.load(path)
            self.assertEqual(saved_document.metadata["prompt_id"], "new-id")
            self.assertIn("{pq}?", saved_document.content)
            client_class.return_value.prompts.create.assert_called_once_with(
                prompt=sentinel.prompt,
            )
            client_class.return_value.prompts.update.assert_not_called()

    def test_load_vertex_prompts_fetches_each_markdown_id(self):
        documents = [
            prompt_manager.PromptDocument(
                path=Path(f"prompt-{index}.md"),
                model="test-model",
                content="# System Prompt\nInstructions.\n\n# User Prompt\n{pq}?",
                prompt_id=f"id-{index}",
            )
            for index in range(2)
        ]
        saved_prompts = [
            prompt_manager.build_vertex_prompt(document) for document in documents
        ]
        with (
            patch.object(
                prompt_manager,
                "get_vertex_settings",
                return_value=("project", "location"),
            ),
            patch.object(
                prompt_manager, "load_prompt_documents", return_value=documents
            ),
            patch.object(prompt_manager.agentplatform, "Client") as client_class,
        ):
            client_class.return_value.prompts.get.side_effect = saved_prompts

            loaded = prompt_manager.load_vertex_prompts()

        self.assertEqual(
            [entry[0] for entry in loaded],
            ["prompt-0.md", "prompt-1.md"],
        )
        self.assertEqual(
            [call.kwargs["prompt_id"] for call in client_class.return_value.prompts.get.call_args_list],
            ["id-0", "id-1"],
        )


if __name__ == "__main__":
    unittest.main()
