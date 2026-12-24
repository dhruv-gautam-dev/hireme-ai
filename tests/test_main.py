# Unit tests for backend/main.py enabling commit-chef to validate optimizations offline.
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def _load_main_module():
    """Import backend.main with dotenv loading and Groq client construction mocked."""
    if "backend.main" in sys.modules:
        return sys.modules["backend.main"]
    with patch("dotenv.load_dotenv"), patch("groq.Groq"):
        return importlib.import_module("backend.main")


main = _load_main_module()


def _make_completion(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class TestReadPdf:
    def test_extracts_and_joins_text_from_multiple_pages(self, monkeypatch):
        pages = [
            SimpleNamespace(extract_text=lambda: "Page one"),
            SimpleNamespace(extract_text=lambda: "Page two"),
        ]
        mock_reader = MagicMock(return_value=SimpleNamespace(pages=pages))
        monkeypatch.setattr(main, "PdfReader", mock_reader)

        pdf_path = Path("sample_resume.pdf")
        result = main.read_pdf(pdf_path)

        mock_reader.assert_called_once_with(pdf_path)
        assert result == "Page one\nPage two\n"

    def test_skips_empty_and_none_pages(self, monkeypatch):
        pages = [
            SimpleNamespace(extract_text=lambda: "Header"),
            SimpleNamespace(extract_text=lambda: ""),
            SimpleNamespace(extract_text=lambda: None),
            SimpleNamespace(extract_text=lambda: "Footer"),
        ]
        monkeypatch.setattr(
            main, "PdfReader", MagicMock(return_value=SimpleNamespace(pages=pages))
        )

        assert main.read_pdf(Path("sparse.pdf")) == "Header\nFooter\n"

    def test_returns_empty_string_for_pdf_with_no_pages(self, monkeypatch):
        monkeypatch.setattr(
            main, "PdfReader", MagicMock(return_value=SimpleNamespace(pages=[]))
        )

        assert main.read_pdf(Path("empty.pdf")) == ""

    def test_returns_empty_string_when_all_pages_blank(self, monkeypatch):
        pages = [
            SimpleNamespace(extract_text=lambda: None),
            SimpleNamespace(extract_text=lambda: ""),
        ]
        monkeypatch.setattr(
            main, "PdfReader", MagicMock(return_value=SimpleNamespace(pages=pages))
        )

        assert main.read_pdf(Path("scanned.pdf")) == ""


class TestAskCandidate:
    def test_returns_model_response_and_sends_resume_context(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion(
            "I have 2 years of Python experience."
        )
        monkeypatch.setattr(main, "client", mock_client)

        resume = main.Resume(
            name="Alex",
            skills=["Python", "FastAPI"],
            total_experience_years=2.0,
        )
        answer = main.ask_candidate("What are your skills?", resume)

        assert answer == "I have 2 years of Python experience."
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == main.model
        messages = call_kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert "Alex" in messages[0]["content"]
        assert "FastAPI" in messages[0]["content"]
        assert messages[1] == {"role": "user", "content": "What are your skills?"}


class TestParseResume:
    def test_parses_structured_resume_json(self, monkeypatch):
        payload = {
            "name": "Alex",
            "email": "alex@example.com",
            "phone": None,
            "total_experience_years": 2.5,
            "skills": ["Python", "SQL"],
            "experience": [
                {
                    "company": "Acme",
                    "role": "Backend Engineer",
                    "duration": "2024-2026",
                    "description": "Built APIs",
                    "skills_used": "FastAPI",
                }
            ],
            "education": ["B.Tech"],
            "projects": ["HireMe AI"],
            "certifications": [],
        }
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion(
            json.dumps(payload)
        )
        monkeypatch.setattr(main, "client", mock_client)

        parsed = main.parse_resume("Sample resume text")

        assert isinstance(parsed, main.Resume)
        assert parsed.name == "Alex"
        assert parsed.email == "alex@example.com"
        assert parsed.total_experience_years == 2.5
        assert parsed.skills == ["Python", "SQL"]
        assert len(parsed.experience) == 1
        assert parsed.experience[0].company == "Acme"
        assert parsed.certifications == []

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == main.model
        assert call_kwargs["temperature"] == 0
        assert call_kwargs["response_format"] == {"type": "json_object"}
        assert "Sample resume text" in call_kwargs["messages"][1]["content"]

    def test_parses_minimal_empty_json_with_defaults(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion("{}")
        monkeypatch.setattr(main, "client", mock_client)

        parsed = main.parse_resume("")

        assert parsed.name is None
        assert parsed.skills == []
        assert parsed.experience == []
        assert parsed.education == []
        assert parsed.projects == []
        assert parsed.certifications == []

    def test_raises_on_invalid_json_output(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion(
            "not valid json"
        )
        monkeypatch.setattr(main, "client", mock_client)

        with pytest.raises(json.JSONDecodeError):
            main.parse_resume("resume text")


class TestChatEndpoint:
    def test_chat_orchestrates_pdf_parse_and_qa(self, monkeypatch):
        fake_resume = main.Resume(name="Alex", skills=["Python"])
        mock_read = MagicMock(return_value="raw resume text")
        mock_parse = MagicMock(return_value=fake_resume)
        mock_ask = MagicMock(return_value="Python is my primary language.")

        monkeypatch.setattr(main, "read_pdf", mock_read)
        monkeypatch.setattr(main, "parse_resume", mock_parse)
        monkeypatch.setattr(main, "ask_candidate", mock_ask)

        request = main.ChatRequest(question="What is your primary language?")
        result = main.chat(request)

        assert result == {"answer": "Python is my primary language."}
        mock_read.assert_called_once_with(Path("Dhruv_SoftwareDeveloper_2YOE.pdf"))
        mock_parse.assert_called_once_with(resume_text="raw resume text")
        mock_ask.assert_called_once_with("What is your primary language?", fake_resume)
