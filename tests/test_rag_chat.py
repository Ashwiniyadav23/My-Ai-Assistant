import io
import unittest
from unittest.mock import patch

import app
from safety import SafetyCheckError


class RagChatTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def test_chat_uses_retrieved_excerpt_and_returns_source(self):
        context = [{"source": "course.txt", "text": "RAG retrieves relevant chunks."}]
        with patch.object(app, "check_input") as check_input, patch.object(
            app, "check_output"
        ) as check_output, patch.object(
            app.rag_store, "retrieve_context", return_value=context
        ), patch.object(
            app.ollama,
            "chat",
            return_value={"message": {"content": "It retrieves relevant chunks."}},
        ) as chat:
            response = self.client.post("/chat", json={"message": "What does RAG do?"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["sources"], ["course.txt"])
        check_input.assert_called_once_with("chat", "What does RAG do?")
        check_output.assert_called_once_with(
            "chat", "What does RAG do?", "It retrieves relevant chunks."
        )
        self.assertIn(
            "RAG retrieves relevant chunks.",
            chat.call_args.kwargs["messages"][1]["content"],
        )

    def test_upload_indexes_text_document(self):
        with patch.object(app.rag_store, "index_document", return_value=1) as index_document, patch.object(
            app.rag_store,
            "list_sources",
            return_value=["course.txt"],
        ):
            response = self.client.post(
                "/knowledge/upload",
                data={"files": (io.BytesIO(b"RAG stores document chunks."), "course.txt")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.get_json()["indexed"],
            [{"name": "course.txt", "chunks": 1}],
        )
        index_document.assert_called_once_with("course.txt", "RAG stores document chunks.")

    def test_upload_rejects_unsupported_file_type(self):
        with patch.object(app.rag_store, "index_document") as index_document:
            response = self.client.post(
                "/knowledge/upload",
                data={"files": (io.BytesIO(b"not a document"), "script.py")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 400)
        index_document.assert_not_called()

    def test_chat_does_not_return_unsafe_model_output(self):
        with patch.object(app, "check_input"), patch.object(
            app,
            "check_output",
            side_effect=SafetyCheckError(
                "This content was blocked by the safety classifier.",
                502,
                stage="output",
                categories=("S2",),
            ),
        ), patch.object(
            app.rag_store, "retrieve_context", return_value=[]
        ), patch.object(
            app.ollama,
            "chat",
            return_value={"message": {"content": "unsafe generated content"}},
        ):
            response = self.client.post("/chat", json={"message": "A test question"})

        self.assertEqual(response.status_code, 502)
        self.assertNotIn("reply", response.get_json())
        self.assertEqual(response.get_json()["categories"], ["S2"])


if __name__ == "__main__":
    unittest.main()
