import json
import os
import subprocess
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import simple_honyaku as sh


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class ResolveProviderTest(unittest.TestCase):
    def test_claude_defaults_to_sonnet(self):
        self.assertEqual(sh.resolve_provider("claude", None), ("claude", "sonnet"))
        self.assertEqual(sh.resolve_provider("claude", "opus"), ("claude", "opus"))

    def test_codex_is_alias_for_openai(self):
        self.assertEqual(
            sh.resolve_provider("codex", None), ("openai", "gpt-6.2-sol")
        )
        self.assertEqual(
            sh.resolve_provider("openai", None), ("openai", "gpt-6.2-sol")
        )
        self.assertEqual(sh.resolve_provider("openai", "some-model"), ("openai", "some-model"))


class CacheKeyTest(unittest.TestCase):
    def test_claude_key_matches_legacy_formula(self):
        texts = ["Hello.", "World."]
        legacy = sha256(
            json.dumps(["sonnet", sh.PROMPT, sh.SCHEMA, texts]).encode()
        ).hexdigest()
        self.assertEqual(sh.cache_key("claude", "sonnet", texts), legacy)

    def test_keys_differ_by_provider_and_model(self):
        texts = ["Hello."]
        keys = {
            sh.cache_key("claude", "sonnet", texts),
            sh.cache_key("openai", None, texts),
            sh.cache_key("openai", "default", texts),
            sh.cache_key("openai", "some-model", texts),
        }
        self.assertEqual(len(keys), 4)


class ParseTranslationsTest(unittest.TestCase):
    def test_orders_by_id_and_strips(self):
        structured = {
            "translations": [
                {"id": 1, "text": " 世界 "},
                {"id": 0, "text": "こんにちは"},
            ]
        }
        self.assertEqual(
            sh.parse_translations(structured, ["Hello", "World"], "Codex"),
            ["こんにちは", "世界"],
        )

    def test_rejects_missing_duplicate_and_empty(self):
        cases = [
            {"translations": [{"id": 0, "text": "a"}]},
            {
                "translations": [
                    {"id": 0, "text": "a"},
                    {"id": 0, "text": "b"},
                ]
            },
            {
                "translations": [
                    {"id": 0, "text": "a"},
                    {"id": 1, "text": "  "},
                ]
            },
            {"translations": "nope"},
            None,
        ]
        for structured in cases:
            with self.subTest(structured=structured):
                with self.assertRaises(RuntimeError):
                    sh.parse_translations(structured, ["a", "b"], "Codex")


class ClaudeBatchTest(unittest.TestCase):
    def test_command_and_env(self):
        envelope = {
            "is_error": False,
            "structured_output": {"translations": [{"id": 0, "text": "訳"}]},
        }
        env = dict.fromkeys((
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_VERTEX",
            "CLAUDE_CODE_USE_FOUNDRY",
            "CLAUDE_CODE_SIMPLE",
        ), "secret")
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                sh.subprocess, "run", return_value=completed(json.dumps(envelope))
            ) as run,
        ):
            self.assertEqual(sh.translate_batch(["Hello"], "sonnet"), ["訳"])
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["claude", "-p"])
        self.assertIn("--safe-mode", command)
        self.assertEqual(command[command.index("--model") + 1], "sonnet")
        self.assertEqual(
            json.loads(run.call_args.kwargs["input"]),
            [{"id": 0, "text": "Hello"}],
        )
        for key in env:
            self.assertNotIn(key, run.call_args.kwargs["env"])


class OpenAIBatchTest(unittest.TestCase):
    def fake_run(self, translations):
        def run(command, **kwargs):
            output = Path(command[command.index("--output-last-message") + 1])
            output.write_text(
                json.dumps({"translations": translations}), encoding="utf-8"
            )
            schema = Path(command[command.index("--output-schema") + 1])
            self.assertEqual(json.loads(schema.read_text(encoding="utf-8")), sh.SCHEMA)
            return completed()

        return run

    def test_command_env_and_result_without_model(self):
        env = dict.fromkeys(
            ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"), "secret"
        )
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                sh.subprocess,
                "run",
                side_effect=self.fake_run([{"id": 0, "text": "訳"}]),
            ) as run,
        ):
            self.assertEqual(sh.translate_batch(["Hello"], provider="openai"), ["訳"])
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["codex", "exec"])
        for flag in (
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
        ):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
        self.assertEqual(command[command.index("--color") + 1], "never")
        pairs = list(zip(command, command[1:]))
        for setting in (
            'forced_login_method="chatgpt"',
            'model_reasoning_effort="low"',
            "project_doc_max_bytes=0",
            'web_search="disabled"',
            'approval_policy="never"',
        ):
            self.assertIn(("-c", setting), pairs)
        for feature in (
            "shell_tool", "apps", "browser_use", "computer_use",
            "image_generation", "multi_agent", "plugins", "hooks",
        ):
            self.assertIn(("--disable", feature), pairs)
        self.assertEqual(command[command.index("--model") + 1], "gpt-6.2-sol")
        self.assertEqual(command[-1], sh.PROMPT)
        self.assertEqual(
            json.loads(run.call_args.kwargs["input"]),
            [{"id": 0, "text": "Hello"}],
        )
        for key in env:
            self.assertNotIn(key, run.call_args.kwargs["env"])

    def test_model_is_passed_through(self):
        with mock.patch.object(
            sh.subprocess,
            "run",
            side_effect=self.fake_run([{"id": 0, "text": "訳"}]),
        ) as run:
            sh.translate_batch(["Hello"], "some-model", provider="openai")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--model") + 1], "some-model")

    def test_error_tail_and_login_hint(self):
        for prefix in ("boom", "LOGIN", "Auth", "401", "403"):
            with self.subTest(prefix=prefix), mock.patch.object(
                sh.subprocess, "run",
                return_value=completed(stderr=prefix + "x" * 1000, returncode=7),
            ):
                with self.assertRaises(RuntimeError) as error:
                    sh.translate_batch(["Hello"], provider="openai")
                message = str(error.exception)
                self.assertIn("終了コード 7", message)
                self.assertEqual(message.splitlines()[1], "（前略）" + "x" * 1000)
                self.assertEqual("codex login" in message, prefix != "boom")

    def test_error_line_excludes_echoed_input(self):
        stderr = "user\nsecret passage\nERROR: model_not_found\n"
        with mock.patch.object(
            sh.subprocess, "run", return_value=completed(stderr=stderr, returncode=1)
        ):
            with self.assertRaises(RuntimeError) as error:
                sh.translate_batch(["Hello"], provider="openai")
        self.assertIn("ERROR: model_not_found", str(error.exception))
        self.assertNotIn("secret passage", str(error.exception))

    def test_error_falls_back_to_stdout(self):
        with mock.patch.object(
            sh.subprocess, "run", return_value=completed(stdout="401", returncode=1)
        ):
            with self.assertRaisesRegex(RuntimeError, "codex login") as error:
                sh.translate_batch(["Hello"], provider="openai")
            self.assertIn("401", str(error.exception))

    def test_missing_executable(self):
        with mock.patch.object(sh.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "インストール"):
                sh.translate_batch(["Hello"], provider="openai")


class CheckOpenAILoginTest(unittest.TestCase):
    def test_accepts_chatgpt_login(self):
        with mock.patch.object(
            sh.subprocess,
            "run",
            return_value=completed(stdout="Logged in using ChatGPT"),
        ) as run:
            sh.check_openai_login()
        self.assertEqual(run.call_args.args[0], ["codex", "login", "status"])

    def test_accepts_stripped_stderr_line(self):
        with mock.patch.object(
            sh.subprocess, "run",
            return_value=completed(stderr="notice\n Logged in using ChatGPT \n"),
        ):
            sh.check_openai_login()

    def test_rejects_invalid_login(self):
        for result in (
            completed(stderr="Logged in using ChatGPT", returncode=1),
            completed(stdout="Logged in using an API key"),
            completed(stderr="Not logged in"),
            completed(stdout="Logged in using ChatGPT failed"),
            completed(stdout="unknown"),
        ):
            with self.subTest(result=result), mock.patch.object(
                sh.subprocess, "run", return_value=result
            ):
                with self.assertRaisesRegex(RuntimeError, "codex login"):
                    sh.check_openai_login()


@mock.patch.object(sh, "BATCH_ITEMS", 1)
@mock.patch.object(sh, "check_openai_login")
@mock.patch.object(sh, "translate_batch")
class TranslateTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name) / "cache.sqlite3"
        self.passages = [sh.Passage(text, "text", (1,)) for text in "abc"]

    def translate(self, provider="openai"):
        return sh.translate(self.passages, None, self.cache, 1, provider=provider)

    def test_cached_batches_skip_login_and_translation_for_both_names(self, batch, login):
        batch.side_effect = [["甲"], ["乙"], ["丙"]]
        expected = ["甲", "乙", "丙"]
        self.assertEqual(self.translate(), expected)
        login.assert_called_once_with()
        login.reset_mock()
        batch.reset_mock()
        for provider in ("codex", "openai"):
            with self.subTest(provider=provider):
                self.assertEqual(self.translate(provider), expected)
                login.assert_not_called()
                batch.assert_not_called()

    def test_failure_stops_submission_and_preserves_success(self, batch, login):
        calls = [
            mock.call([text], "gpt-6.2-sol", provider="openai") for text in "abc"
        ]
        batch.side_effect = [["甲"], RuntimeError("失敗")]
        with self.assertRaisesRegex(RuntimeError, "2/3"):
            self.translate()
        self.assertEqual(batch.call_args_list, calls[:2])
        batch.reset_mock()
        batch.side_effect = [["乙"], ["丙"]]
        self.assertEqual(self.translate(), ["甲", "乙", "丙"])
        self.assertEqual(batch.call_args_list, calls[1:])


if __name__ == "__main__":
    unittest.main()
