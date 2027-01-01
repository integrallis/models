"""Fixtures for scripts/verify-workflow-caches.py (#587): every known bypass must fail the guard.

Run: python3 -I -m unittest discover -s scripts/tests -p 'test_verify_workflow_caches.py'
Each case writes a real .github tree beside a copy of the repository's model-fixtures.properties
and runs the guard on it. verifyGithubWorkflows runs this suite.
"""

import importlib.util
import pathlib
import shutil
import tempfile
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("guard", ROOT / "scripts" / "verify-workflow-caches.py")
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)

GATE = "${{ success() && github.event_name == 'push' && github.ref == 'refs/heads/main' }}"


def workflow(steps):
    return "name: fixture\non: [push]\njobs:\n  job:\n    runs-on: ubuntu-latest\n    steps:\n" + textwrap.indent(
        textwrap.dedent(steps).strip("\n") + "\n", "      ")


class CacheGuardTest(unittest.TestCase):

    def run_guard(self, files):
        directory = pathlib.Path(tempfile.mkdtemp(prefix="cache-guard-"))
        self.addCleanup(shutil.rmtree, directory)
        properties = directory / GUARD.PROPERTIES
        properties.parent.mkdir(parents=True)
        shutil.copy2(ROOT / GUARD.PROPERTIES, properties)
        for name, text in files.items():
            path = directory / ".github" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return GUARD.check(directory)[0]

    def assert_refused(self, files, fragment):
        errors = self.run_guard(files)
        self.assertTrue(any(fragment in error for error in errors), "expected %r in %s" % (fragment, errors))

    # The baseline every bypass is a mutation of: restore, and a gated save of a sized group.
    def test_the_compliant_baseline_passes(self):
        self.assertEqual(self.run_guard({"workflows/ok.yml": workflow("""
            - name: Key
              id: keys
              run: python3 -I scripts/fixture-cache-key.py props group qwen3_0_6b_q4_0 >> "$GITHUB_OUTPUT"
            - uses: actions/cache/restore@v5
              with:
                path: ${{ steps.keys.outputs.paths }}
                key: ${{ steps.keys.outputs.key }}
            - name: Save
              if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ${{ steps.keys.outputs.paths }}
                key: ${{ steps.keys.outputs.key }}
            """)}), [])

    def test_the_repository_passes(self):
        self.assertEqual(GUARD.check(ROOT)[0], [])

    # 1-2: `uses:` is normalised before it is compared.
    def test_a_quoted_combined_cache_action_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: "actions/cache@v5"
              with:
                path: x
                key: k
            """)}, "actions/cache can save from pull requests")

    def test_a_differently_cased_combined_cache_action_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: Actions/Cache@v5
              with:
                path: x
                key: k
            """)}, "actions/cache can save from pull requests")

    def test_a_quoted_self_caching_action_is_still_recognised(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: 'actions/setup-java@v5'
              with:
                distribution: temurin
                java-version: 25
                cache: "maven"
            """)}, "actions/setup-java caches by itself")

    # 3: .yaml workflows are scanned too.
    def test_a_yaml_extension_workflow_is_scanned(self):
        self.assert_refused({"workflows/a.yaml": workflow("""
            - uses: actions/cache@v5
              with:
                path: x
                key: k
            """)}, "actions/cache can save")

    # 4: composite actions are scanned.
    def test_a_composite_action_is_scanned(self):
        self.assert_refused({"actions/warm/action.yml": textwrap.dedent("""
            name: warm
            runs:
              using: composite
              steps:
                - uses: actions/cache@v5
                  with:
                    path: x
                    key: k
            """)}, "actions/cache can save")

    # 5: any other cache action.
    def test_a_third_party_cache_action_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: buildjet/cache@v4
              with:
                path: x
                key: k
            """)}, "buildjet/cache can save")

    # 6, and the same rule for setup-node, setup-go and setup-uv.
    def test_setup_java_with_a_cache_input_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/setup-java@v5
              with:
                distribution: temurin
                java-version: 25
                cache: gradle
            """)}, "actions/setup-java caches by itself")

    def test_setup_node_with_an_npm_cache_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/setup-node@v6
              with:
                node-version: 20
                cache: npm
            """)}, "actions/setup-node caches by itself")

    def test_setup_go_caches_by_default_and_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/setup-go@v5
              with:
                go-version: "1.23"
            """)}, "actions/setup-go caches by itself")

    def test_setup_uv_caches_by_default_and_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: astral-sh/setup-uv@v8
            """)}, "setup-uv caches by default")

    # 7: setup-gradle may not be told to save from pull requests.
    def test_setup_gradle_with_cache_read_only_false_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: gradle/actions/setup-gradle@v6
              with:
                cache-read-only: false
            """)}, "cache-read-only other than true")

    # 8: the save gate is a conjunction.
    def test_a_save_gate_with_an_or_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' || true }}
              uses: actions/cache/save@v5
              with:
                path: x
                key: k
            """)}, "a save must be gated")

    def test_an_or_inside_a_parenthesised_conjunct_is_refused_even_beside_the_required_gate(self):
        # Both required conjuncts are present, so only the no-|| rule can catch this one.
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' && (inputs.force || true) }}
              uses: actions/cache/save@v5
              with:
                path: x
                key: k
            """)}, "a save must be gated")

    def test_a_save_that_runs_after_cancellation_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: ${{ !cancelled() && github.event_name == 'push' && github.ref == 'refs/heads/main' }}
              uses: actions/cache/save@v5
              with:
                path: x
                key: k
            """)}, "a save must be gated")

    def test_an_ungated_save_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/cache/save@v5
              with:
                path: x
                key: k
            """)}, "a save must be gated")

    # 9-10: literal model paths count toward the budget, or are refused when they cannot be sized.
    def test_a_literal_save_of_a_large_model_is_over_budget(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm/models/Qwen3-8B-Q4_K_M.gguf
                key: qwen3-8b
            """)}, "over the")

    def test_a_literal_save_of_an_unpinned_model_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: |
                  ~/.jvllm/models/not-a-pinned-model.gguf
                key: unknown
            """)}, "is not a pinned fixture")

    def test_one_key_saved_by_two_steps_is_refused(self):
        save = """
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: x
                key: same-key
            """
        self.assert_refused({"workflows/a.yml": workflow(save), "workflows/b.yml": workflow(save)},
                            "is saved by two steps")


if __name__ == "__main__":
    unittest.main()
