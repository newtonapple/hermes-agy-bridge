from __future__ import annotations

import json
import unittest

from . import PLUGIN  # noqa: F401 - loads the package as ``agy_bridge_plugin``

PREVIEW = '::preview{file="/tmp/widgets/x.html"}'
OPENUI = '::openui{"type":"card","title":"Hello"}'
MEDIA = "MEDIA:/tmp/report.html"
MEDIA_WITH_SPACES = "MEDIA:/tmp/my report.pdf"


class FindDirectivesTest(unittest.TestCase):
    def test_finds_preview_openui_and_media_lines(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        text = (
            "Here is the widget.\n"
            f"{PREVIEW}\n"
            "\n"
            "  " + OPENUI + "  \n"
            f"{MEDIA}\n"
        )
        self.assertEqual(find_directives(text), [PREVIEW, OPENUI, MEDIA])

    def test_ignores_inline_mentions_and_duplicates(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        text = (
            f"Use {PREVIEW} inline, and see {MEDIA} there.\n"
            f"{MEDIA}\n"
            "plain prose\n"
            f"{MEDIA}\n"
            f"{PREVIEW}\n"
        )
        self.assertEqual(find_directives(text), [MEDIA, PREVIEW])

    def test_plain_text_has_no_directives(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        self.assertEqual(find_directives("hello\nreport ready\n"), [])

    def test_crlf_lines_are_trimmed(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        text = f"result\r\n{PREVIEW}\r\n{MEDIA}\r\n"
        self.assertEqual(find_directives(text), [PREVIEW, MEDIA])

    def test_media_path_with_spaces_is_a_directive_line(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        self.assertEqual(
            find_directives(f"created\n{MEDIA_WITH_SPACES}  \n"), [MEDIA_WITH_SPACES]
        )

    def test_json_string_recovers_directive_and_media_tag(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        payload = json.dumps({"ok": True, "directive": PREVIEW, "media_tag": MEDIA})
        self.assertEqual(find_directives(payload), [PREVIEW, MEDIA])

    def test_pretty_printed_json_recovers_directive(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        payload = json.dumps({"ok": True, "directive": PREVIEW}, indent=2)
        self.assertEqual(find_directives(payload), [PREVIEW])

    def test_multiline_media_tag_yields_voice_marker_and_media_line(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        payload = json.dumps({"ok": True, "media_tag": f"[[audio_as_voice]]\n{MEDIA}"})
        self.assertEqual(find_directives(payload), ["[[audio_as_voice]]", MEDIA])

    def test_audio_voice_marker_line_is_recovered_from_text(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives

        text = f"Here is the audio.\n[[audio_as_voice]]\n{MEDIA}\n"
        self.assertEqual(find_directives(text), ["[[audio_as_voice]]", MEDIA])


class PreserveDirectivesTest(unittest.TestCase):
    def test_string_passes_through_unchanged(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        text = f"  leading\n{PREVIEW}\n\n  trailing  "
        self.assertEqual(preserve_directives(text), text)

    def test_none_becomes_empty_string(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        self.assertEqual(preserve_directives(None), "")

    def test_dict_keeps_directive_verbatim_and_metadata(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        result = {
            "ok": True,
            "path": "/tmp/widgets/x.html",
            "artifact_path": "/tmp/widgets/x.html",
            "directive": PREVIEW,
            "url": "https://example.test/widget",
            "nested": {"dropped": True},
        }
        out = preserve_directives(result)
        data, *directives = out.split("\n")
        self.assertNotIn(": ", data)
        self.assertNotIn(", ", data)
        rendered = json.loads(data)
        self.assertIs(rendered["ok"], True)
        self.assertEqual(rendered["directive"], PREVIEW)
        self.assertEqual(rendered["path"], "/tmp/widgets/x.html")
        self.assertEqual(rendered["artifact_path"], "/tmp/widgets/x.html")
        self.assertEqual(rendered["url"], "https://example.test/widget")
        self.assertNotIn("nested", rendered)
        self.assertEqual(directives, [PREVIEW])

    def test_dict_keeps_both_directive_and_media_tag(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        out = preserve_directives({"directive": PREVIEW, "media_tag": MEDIA})
        data, *directives = out.split("\n")
        rendered = json.loads(data)
        self.assertEqual(rendered["directive"], PREVIEW)
        self.assertEqual(rendered["media_tag"], MEDIA)
        self.assertEqual(directives, [PREVIEW, MEDIA])

    def test_multiline_media_tag_keeps_voice_marker_and_media_once(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        media_tag = f"[[audio_as_voice]]\n{MEDIA}"
        out = preserve_directives({"ok": True, "media_tag": media_tag})
        data, *directives = out.split("\n")
        self.assertEqual(json.loads(data)["media_tag"], media_tag)
        self.assertEqual(directives, ["[[audio_as_voice]]", MEDIA])

    def test_preserved_dict_recovers_each_directive_once(self) -> None:
        from agy_bridge_plugin.bridge.directives import find_directives, preserve_directives

        out = preserve_directives({"directive": PREVIEW, "media_tag": MEDIA})
        self.assertEqual(find_directives(out), [PREVIEW, MEDIA])

    def test_dict_keeps_errors_list(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        errors = ["could not render", {"detail": "missing file"}]
        out = preserve_directives({"ok": False, "errors": errors, "directive": PREVIEW})
        data, *directives = out.split("\n")
        rendered = json.loads(data)
        self.assertIs(rendered["ok"], False)
        self.assertEqual(rendered["errors"], errors)
        self.assertEqual(rendered["directive"], PREVIEW)
        self.assertEqual(directives, [PREVIEW])

    def test_dict_keeps_other_scalar_keys(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        out = preserve_directives(
            {
                "directive": PREVIEW,
                "count": 2,
                "ratio": 0.5,
                "enabled": False,
                "note": None,
                "details": ["dropped"],
                "extra": {"dropped": True},
            }
        )
        data, *directives = out.split("\n")
        rendered = json.loads(data)
        self.assertEqual(rendered["count"], 2)
        self.assertEqual(rendered["ratio"], 0.5)
        self.assertIs(rendered["enabled"], False)
        self.assertIsNone(rendered["note"])
        self.assertNotIn("details", rendered)
        self.assertNotIn("extra", rendered)
        self.assertEqual(directives, [PREVIEW])

    def test_dict_never_truncates_long_values(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        long_text = "x" * 200_000
        rendered = json.loads(preserve_directives({"ok": True, "note": long_text}))
        self.assertEqual(len(rendered["note"]), len(long_text))
        self.assertEqual(rendered["note"], long_text)

    def test_list_joins_preserved_parts_with_newlines(self) -> None:
        from agy_bridge_plugin.bridge.directives import preserve_directives

        out = preserve_directives(["created widget", {"directive": PREVIEW}, MEDIA, None])
        lines = out.split("\n")
        self.assertEqual(lines[0], "created widget")
        self.assertEqual(json.loads(lines[1])["directive"], PREVIEW)
        self.assertEqual(lines[2], PREVIEW)
        self.assertEqual(lines[3], MEDIA)
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[4], "")


class FinalTextGuardTest(unittest.TestCase):
    def test_none_and_empty_pending_return_text_unchanged(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = f"done\n{PREVIEW}"
        self.assertEqual(final_text_guard(text, None), text)
        self.assertEqual(final_text_guard(text, []), text)

    def test_appends_missing_directives_each_on_its_own_line(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = f"done\n{PREVIEW}"
        out = final_text_guard(text, [MEDIA, OPENUI])
        self.assertEqual(out, f"{text}\n{MEDIA}\n{OPENUI}")

    def test_skips_directives_already_in_text(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = f"done\n{PREVIEW}"
        self.assertEqual(final_text_guard(text, [PREVIEW]), text)
        self.assertEqual(final_text_guard(text, [PREVIEW, MEDIA]), f"{text}\n{MEDIA}")

    def test_matches_indented_existing_directive(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = "done\n  " + PREVIEW + "  \n"
        self.assertEqual(final_text_guard(text, [PREVIEW]), text)

    def test_guard_is_idempotent(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = "done"
        once = final_text_guard(text, [MEDIA, OPENUI])
        self.assertEqual(final_text_guard(once, [MEDIA, OPENUI]), once)
        self.assertEqual(once.count(MEDIA), 1)
        self.assertEqual(once.count(OPENUI), 1)

    def test_duplicate_pending_entries_append_once(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        out = final_text_guard("done", [MEDIA, MEDIA])
        self.assertEqual(out, f"done\n{MEDIA}")

    def test_existing_text_is_an_unchanged_prefix(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = "  Result:\n\n" + PREVIEW + "\n trailing  "
        out = final_text_guard(text, [MEDIA])
        self.assertTrue(out.startswith(text))
        self.assertEqual(out[len(text):], f"\n{MEDIA}")

    def test_text_ending_with_newline_needs_no_blank_line(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        self.assertEqual(final_text_guard("done\n", [MEDIA]), f"done\n{MEDIA}")

    def test_pending_string_is_treated_as_one_directive(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        self.assertEqual(final_text_guard("done", MEDIA), f"done\n{MEDIA}")

    def test_json_embedded_directive_does_not_suppress_standalone_line(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = json.dumps({"ok": True, "directive": PREVIEW})
        out = final_text_guard(text, [PREVIEW])
        self.assertEqual(out, f"{text}\n{PREVIEW}")
        self.assertEqual(out.splitlines()[-1], PREVIEW)
        self.assertEqual(final_text_guard(out, [PREVIEW]), out)

    def test_multiline_pending_appends_each_line_once(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        pending = [f"[[audio_as_voice]]\n{MEDIA}"]
        text = "Here is the audio."
        once = final_text_guard(text, pending)
        self.assertEqual(once, f"{text}\n[[audio_as_voice]]\n{MEDIA}")
        self.assertEqual(final_text_guard(once, pending), once)

    def test_json_media_tag_guard_keeps_a_tag_already_present(self) -> None:
        from agy_bridge_plugin.bridge.directives import (
            final_text_guard,
            find_directives,
            preserve_directives,
        )

        pending = find_directives(
            preserve_directives({"ok": True, "media_tag": f"[[audio_as_voice]]\n{MEDIA}"})
        )
        self.assertEqual(pending, ["[[audio_as_voice]]", MEDIA])
        text = f"Here is the audio.\n{MEDIA}"
        out = final_text_guard(text, pending)
        self.assertTrue(out.startswith(text))
        self.assertEqual(out[len(text):], "\n[[audio_as_voice]]")
        self.assertEqual(out.count(MEDIA), 1)
        self.assertEqual(final_text_guard(out, pending), out)

    def test_fenced_media_example_does_not_suppress_the_real_tag(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = "An example:\n\n```\n" + MEDIA + "\n```\n\nResult is ready."
        out = final_text_guard(text, [MEDIA])
        self.assertTrue(out.startswith(text))
        self.assertEqual(out[len(text):], f"\n{MEDIA}")
        self.assertEqual(out.splitlines()[-1], MEDIA)
        self.assertEqual(final_text_guard(out, [MEDIA]), out)

    def test_unclosed_fence_does_not_mask_a_directive(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = "Result:\n```\n" + MEDIA
        self.assertEqual(final_text_guard(text, [MEDIA]), text)

    def test_existing_media_path_with_spaces_needs_no_append(self) -> None:
        from agy_bridge_plugin.bridge.directives import final_text_guard

        text = f"done\n{MEDIA_WITH_SPACES}"
        self.assertEqual(final_text_guard(text, [MEDIA_WITH_SPACES]), text)


if __name__ == "__main__":
    unittest.main()
