"""Fixtures for scripts/verify-workflow-caches.py (#587): every known bypass must fail the guard.

Run: python3 -I -m unittest discover -s scripts/tests -p 'test_verify_workflow_caches.py'
Each case writes a real .github tree beside a copy of the repository's model-fixtures.properties
and runs the guard on it. verifyGithubWorkflows runs this suite. Out of scope, as in the guard:
run: steps calling the cache HTTP API, and scripts using the @actions/cache package.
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
              run: python3 -I scripts/fixture-cache-key.py backend-java/src/test/resources/model-fixtures.properties group qwen3_0_6b_q4_0 >> "$GITHUB_OUTPUT"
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

    # The bypasses of the line-based guard, which a parsed tree removes as a class (#588 review).
    def test_a_flow_mapping_step_is_parsed(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - {uses: actions/cache@v5, with: {path: x, key: y}}
            """)}, "actions/cache can save")

    def test_an_alias_of_a_cache_step_in_another_job_is_resolved(self):
        self.assert_refused({"workflows/a.yml": textwrap.dedent("""
            name: fixture
            on: [push]
            jobs:
              a:
                runs-on: x
                steps:
                  - &restore {uses: actions/cache/restore@v5, with: {path: x, key: y}}
                  - &combined {uses: actions/cache@v5, with: {path: x, key: y}}
              b:
                runs-on: x
                steps:
                  - *restore
                  - *combined
            """)}, "actions/cache can save")

    def test_a_flow_map_cache_input_on_a_setup_action_is_parsed(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/setup-node@v6
              with: {node-version: 22, cache: npm}
            """)}, "actions/setup-node caches by itself")

    def test_a_save_of_the_models_parent_directory_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm
                key: k
            """)}, "neither a pinned fixture nor an allowed path")

    def test_a_save_path_built_from_env_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ${{ env.MODELS }}/Qwen3-8B-Q4_K_M.gguf
                key: k
            """)}, "may not interpolate")

    def test_a_save_path_built_from_the_matrix_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ${{ matrix.path }}
                key: k
            """)}, "may not interpolate")

    def test_a_save_in_a_matrix_job_is_refused(self):
        text = workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm/models/Qwen3-0.6B-Q4_0.gguf
                key: k
            """).replace("    runs-on: ubuntu-latest\n", "    runs-on: ubuntu-latest\n    strategy:\n      matrix:\n        os: [a, b]\n")
        self.assert_refused({"workflows/a.yml": text}, "races every leg")

    def test_a_local_action_outside_github_actions_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: ./tools/ci/x
            """)}, "outside .github/actions")

    def test_a_local_action_under_the_checkout_directory_is_scanned(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: ./models/.github/actions/warm
            """), "actions/warm/action.yml": textwrap.dedent("""
            runs:
              using: composite
              steps:
                - uses: actions/cache@v5
                  with: {path: x, key: y}
            """)}, "actions/cache can save")

    def test_an_external_reusable_workflow_is_refused(self):
        self.assert_refused({"workflows/a.yml": textwrap.dedent("""
            name: fixture
            on: [pull_request]
            jobs:
              a:
                uses: someorg/repo/.github/workflows/cache-everything.yml@main
            """)}, "from another repository is not allowed")

    # Gate forms a parser makes visible.
    def test_a_gate_interpolated_in_halves_is_an_always_true_string_and_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: ${{ github.event_name == 'push' }} && ${{ github.ref == 'refs/heads/main' }}
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm/models/Qwen3-0.6B-Q4_0.gguf
                key: k
            """)}, "a save must be gated")

    def test_a_required_gate_followed_by_an_interpolation_is_an_always_true_string(self):
        # Both required conjuncts are present as text, so only the single-expression rule sees that
        # GitHub evaluates this as a non-empty string, which is always true.
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: github.event_name == 'push' && github.ref == 'refs/heads/main' && ${{ true }}
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm/models/Qwen3-0.6B-Q4_0.gguf
                key: k
            """)}, "a save must be gated")

    def test_a_wrapped_gate_with_text_after_it_is_an_always_true_string(self):
        # The interpolation alone is a valid gate; GitHub evaluates the whole value as a string.
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' }} || true
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm/models/Qwen3-0.6B-Q4_0.gguf
                key: k
            """)}, "a save must be gated")

    def test_a_folded_gate_with_an_or_on_its_second_line_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: >-
                github.event_name == 'push' && github.ref == 'refs/heads/main'
                || true
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm/models/Qwen3-0.6B-Q4_0.gguf
                key: k
            """)}, "a save must be gated")

    def test_a_folded_gate_that_is_a_plain_conjunction_passes(self):
        self.assertEqual(self.run_guard({"workflows/a.yml": workflow("""
            - if: >-
                github.event_name == 'push' &&
                github.ref == 'refs/heads/main'
              uses: actions/cache/save@v5
              with:
                path: ~/.jvllm/models/Qwen3-0.6B-Q4_0.gguf
                key: k
            """)}), [])

    def test_a_job_level_gate_does_not_gate_the_step(self):
        text = workflow("""
            - uses: actions/cache/save@v5
              with: {path: ~/.jvllm/models/Qwen3-0.6B-Q4_0.gguf, key: k}
            """).replace("    runs-on: ubuntu-latest\n",
                         "    runs-on: ubuntu-latest\n    if: github.event_name == 'push' && github.ref == 'refs/heads/main'\n")
        self.assert_refused({"workflows/a.yml": text}, "a save must be gated")

    def test_a_save_inside_a_composite_action_is_refused(self):
        self.assert_refused({"actions/x/action.yml": textwrap.dedent("""
            runs:
              using: composite
              steps:
                - if: """ + GATE + """
                  uses: actions/cache/save@v5
                  with: {path: ~/.npm, key: k}
            """)}, "a save inside an action")

    def test_a_literal_key_may_interpolate_only_hash_files(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ~/.npm
                key: npm-${{ matrix.os }}
            """)}, "may interpolate only hashFiles")

    def test_the_guard_fails_closed_without_a_yaml_parser(self):
        previous = GUARD.RUBY
        GUARD.RUBY = "no-such-ruby-interpreter"
        try:
            self.assert_refused({"workflows/a.yml": workflow("""
                - run: echo
                """)}, "cannot be parsed")
        finally:
            GUARD.RUBY = previous

    def test_a_file_that_does_not_parse_fails(self):
        self.assert_refused({"workflows/a.yml": "jobs: [unclosed\n"}, "YAML parse failed")

    # Round three (#588 review): what a lenient read of the file let through.
    def run_raw(self, name, data):
        directory = pathlib.Path(tempfile.mkdtemp(prefix="cache-guard-"))
        self.addCleanup(shutil.rmtree, directory)
        properties = directory / GUARD.PROPERTIES
        properties.parent.mkdir(parents=True)
        shutil.copy2(ROOT / GUARD.PROPERTIES, properties)
        path = directory / ".github" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return GUARD.check(directory)[0]

    def test_a_byte_order_mark_does_not_hide_the_workflow(self):
        errors = self.run_raw("workflows/a.yml", b"\xef\xbb\xbf" + workflow("""
            - uses: actions/cache@v5
              with: {path: x, key: y}
            """).encode())
        self.assertTrue(any("actions/cache can save" in e for e in errors), errors)

    def test_a_crlf_workflow_with_a_valid_gate_passes(self):
        self.assertEqual(self.run_raw("workflows/a.yml", workflow("""
            - if: """ + GATE + """
              uses: actions/cache/save@v5
              with:
                path: ~/.npm
                key: npm-${{ hashFiles('x') }}
            """).replace("\n", "\r\n").encode()), [])

    def test_a_workflow_without_jobs_is_refused(self):
        self.assert_refused({"workflows/a.yml": "name: empty\non: [push]\n"}, "has no jobs mapping")

    def test_an_action_without_runs_is_refused(self):
        self.assert_refused({"actions/x/action.yml": "name: x\ndescription: nothing\n"}, "has no runs mapping")

    def test_more_than_one_document_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("- run: echo") + "---\njobs: {}\n"},
                            "exactly one YAML document")

    def test_a_duplicate_key_is_refused_whichever_value_comes_last(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/cache@v5
              uses: actions/checkout@v5
              with: {path: x, key: y}
            """)}, "duplicate key uses")
        self.assert_refused({"workflows/a.yml": workflow("""
            - name: s
              if: always()
              if: """ + GATE + """
              uses: actions/cache/save@v5
              with: {path: ~/.npm, key: k}
            """)}, "duplicate key if")

    def test_a_duplicate_jobs_key_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/cache@v5
              with: {path: x, key: y}
            """) + "jobs:\n  b:\n    runs-on: x\n    steps:\n      - run: echo\n"}, "duplicate key jobs")

    def test_a_merge_key_is_refused(self):
        self.assert_refused({"workflows/a.yml": textwrap.dedent("""
            name: fixture
            on: [push]
            jobs:
              a:
                runs-on: x
                steps:
                  - &base {uses: actions/checkout@v5}
                  - <<: *base
                    name: merged
            """)}, "merge keys")

    def test_an_explicit_tag_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: !!str actions/checkout@v5
            """)}, "explicit tag")

    def test_yaml_1_1_booleans_are_read_as_github_reads_them(self):
        # GitHub's YAML 1.2 reader sees "no", "yes" and "off" as strings, not booleans.
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: astral-sh/setup-uv@v8
              with: {enable-cache: no}
            """)}, "setup-uv caches by default")
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: gradle/actions/setup-gradle@v6
              with: {cache-read-only: yes}
            """)}, "cache-read-only other than true")
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: actions/setup-java@v5
              with: {distribution: temurin, java-version: 25, cache: off}
            """)}, "actions/setup-java caches by itself")

    def test_a_save_in_a_reusable_workflow_is_refused_whatever_calls_it(self):
        saver = textwrap.dedent("""
            name: saver
            on: workflow_call
            jobs:
              s:
                runs-on: x
                steps:
                  - if: """ + GATE + """
                    uses: actions/cache/save@v5
                    with: {path: ~/.npm, key: npm-literal}
            """)
        caller = textwrap.dedent("""
            name: caller
            on: [push]
            jobs:
              a:
                strategy: {matrix: {n: [1, 2, 3]}}
                uses: ./.github/workflows/saver.yml
              b:
                uses: ./.github/workflows/saver.yml
            """)
        self.assert_refused({"workflows/saver.yml": saver, "workflows/caller.yml": caller},
                            "a save in a workflow_call workflow")

    def key_step(self, run):
        block = "".join("          " + line + "\n" for line in run.rstrip("\n").split("\n"))
        return ("name: fixture\non: [push]\njobs:\n  job:\n    runs-on: ubuntu-latest\n    steps:\n"
                "      - id: k\n        run: |\n" + block +
                "      - if: " + GATE + "\n        uses: actions/cache/save@v5\n        with:\n"
                "          path: ${{ steps.k.outputs.paths }}\n          key: ${{ steps.k.outputs.key }}\n")

    INVOCATION = ("python3 -I scripts/fixture-cache-key.py backend-java/src/test/resources/model-fixtures.properties"
                  " g qwen3_0_6b_q4_0 >> \"$GITHUB_OUTPUT\"")

    def test_a_key_step_that_writes_its_own_paths_is_refused(self):
        self.assert_refused({"workflows/a.yml": self.key_step(
            self.INVOCATION + "\necho 'paths=~/.jvllm' >> \"$GITHUB_OUTPUT\"\n")}, "run exactly one invocation")

    def test_a_key_invocation_in_a_comment_is_refused(self):
        self.assert_refused({"workflows/a.yml": self.key_step(
            "# " + self.INVOCATION + "\nprintf 'key=big\\npaths=~/.jvllm\\n' >> \"$GITHUB_OUTPUT\"\n")},
            "run exactly one invocation")

    def test_a_key_step_against_another_properties_file_is_refused(self):
        self.assert_refused({"workflows/a.yml": self.key_step(self.INVOCATION.replace(
            "backend-java/src/test/resources/model-fixtures.properties", "tiny.properties") + "\n")},
            "run exactly one invocation")

    def test_a_single_key_invocation_passes(self):
        self.assertEqual(self.run_guard({"workflows/a.yml": self.key_step(self.INVOCATION + "\n")}), [])

    def test_a_local_action_path_that_climbs_out_is_refused(self):
        self.assert_refused({"workflows/a.yml": workflow("""
            - uses: ./.github/actions/../../tools/x
            """), "../tools/x/action.yml": "runs:\n  using: composite\n  steps: []\n"},
            "outside .github/actions")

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
