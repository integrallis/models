/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.integrallis.models.backend.purejava.plan;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.integrallis.models.api.OptimizationDecision;
import com.integrallis.models.api.OptimizationStatus;
import com.integrallis.models.backend.purejava.gguf.GgufTensorType;
import com.integrallis.models.backend.purejava.llama.DecoderArchitecture;
import com.integrallis.models.backend.purejava.spi.GgufBatchedMatrixKernel;
import com.integrallis.vectors.core.GgufQ4Kernel;
import com.integrallis.vectors.core.GgufQ6BatchedKernel;
import com.integrallis.vectors.core.GgufQ8BlockMajorKernel;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("unit")
class ExecutionPlannerTest {

  /**
   * A decoder that does not route projections through this planner gets no claims about its file.
   *
   * <p>{@link ModelTopology#mappedArchitecture} hands the planner all-F32 placeholder layers on
   * purpose, so that it does not advertise a batched path the decoder has not got. The planner then
   * evaluated every projection-kernel decision against those placeholders and wrote the outcome as
   * a fact about the artifact: an lfm2moe report carried {@code q4-kernel: UNSUPPORTED "the loaded
   * model has no Q4_0 projection tensors"} for a file whose 132 projection tensors are all Q4_0,
   * and {@code grouped-projections ... qkv: independent} while grouping engaged on every call.
   *
   * <p>Two diagnoses went the wrong way on those lines before the GGUF was read by hand, which is
   * why they are replaced rather than softened, and replaced by something rather than dropped: a
   * reader who finds nothing cannot tell "not planned here" from "not reported".
   */
  @Test
  void aSyntheticTopologyMakesNoClaimsAboutTheModelsProjections() {
    ModelTopology synthetic = ModelTopology.mappedArchitecture("lfm2moe", 2048, 512, 512, 24);

    assertThat(synthetic.projectionTypesDescribeTheModel()).isFalse();

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), synthetic, PureJavaPlanConfiguration.defaults());

    List<String> ids =
        plan.diagnostics().optimizations().stream().map(OptimizationDecision::id).toList();
    assertThat(ids)
        .as("no decision may be reported that was derived from placeholder layer types")
        .doesNotContain(
            "q4-kernel",
            "grouped-projections",
            "mixed-k-projections",
            "q6-batched-kernel",
            "batched-prefill",
            "staged-quantized-ffn",
            "block-major-q8-activations");
    assertThat(ids).contains("projection-kernel-planning");

    OptimizationDecision stated =
        plan.diagnostics().optimizations().stream()
            .filter(decision -> "projection-kernel-planning".equals(decision.id()))
            .findFirst()
            .orElseThrow();
    assertThat(stated.reason())
        .contains("does not route projections through the shared planner")
        .contains("lfm2moe");
    assertThat(stated.settings()).containsEntry("layer-types", "placeholder");

    // Decisions that do not read layer types are still reported, because they were really made.
    assertThat(ids).contains("mapped-model-weights", "vector-fma");
  }

  /** A real topology keeps every decision: the filter must not fire on a model we did read. */
  @Test
  void aTopologyReadFromTheModelStillReportsEveryProjectionDecision() {
    ModelTopology real = uniformTopology(GgufTensorType.Q8_0);

    assertThat(real.projectionTypesDescribeTheModel()).isTrue();

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(runtime("hotspot-c2"), real, PureJavaPlanConfiguration.defaults());

    List<String> ids =
        plan.diagnostics().optimizations().stream().map(OptimizationDecision::id).toList();
    assertThat(ids).contains("q4-kernel", "grouped-projections", "batched-prefill");
    assertThat(ids).doesNotContain("projection-kernel-planning");
  }

  @Test
  void plansQ8GroupingAndBatchedPrefillFromTopology() {
    RuntimeFingerprint runtime = runtime("hotspot-c2");
    ModelTopology topology = uniformTopology(GgufTensorType.Q8_0);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(runtime, topology, PureJavaPlanConfiguration.defaults());

    assertThat(plan.diagnostics().planVersion()).isEqualTo("pure-java-v20");
    assertThat(plan.groupedProjections()).isTrue();
    assertThat(plan.q4Kernel()).isEqualTo(GgufQ4Kernel.WIDENED);
    assertThat(plan.q6BatchedKernel()).isEqualTo(GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
    assertThat(plan.prefillBatchSize()).isEqualTo(32);
    assertThat(plan.finalLayerPrefillPruning()).isTrue();
    assertThat(plan.finalLayerKvOnlyPrefill()).isTrue();
    // Enabled when unset since 2026-10-08, measured byte-identical either way on Q4_0, Q8_0 and
    // Q4_K across the pure-Java and rust-ffm paths.
    assertThat(plan.batchedAttentionValues()).isTrue();
    assertThat(plan.batchedAttentionScores()).isTrue();
    assertThat(plan.diagnostics().environment()).containsEntry("compiler", "hotspot-c2");
    assertThat(plan.diagnostics().environment())
        .containsEntry("vector-provider", "test-vector")
        .containsEntry("active-vector-bits", "256")
        .containsEntry("q4-unsigned-pairwise-supported", "true")
        .containsEntry("gguf-executor", "persistent");
    assertThat(plan.diagnostics().optimization("grouped-projections"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("qkv", "independent")
                  .containsEntry("gate-up", "grouped");
            });
    assertThat(plan.diagnostics().optimization("batched-prefill"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings()).containsEntry("batch-size", "32");
            });
    assertThat(plan.diagnostics().optimization("batched-attention-values"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
    assertThat(plan.diagnostics().optimization("batched-attention-scores"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
    assertThat(plan.diagnostics().optimization("final-layer-prefill-pruning"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
    assertThat(plan.diagnostics().optimization("persistent-row-executor"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("threads", "8")
                  .containsEntry("chunks-per-thread", "2");
            });
  }

  @Test
  void plansFinalLayerPromptPruningForUniformQ4KTopology() {
    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"),
            uniformTopology(GgufTensorType.Q4_K),
            PureJavaPlanConfiguration.defaults());

    assertThat(plan.finalLayerPrefillPruning()).isTrue();
    assertThat(plan.finalLayerKvOnlyPrefill()).isTrue();
    assertThat(plan.diagnostics().optimization("final-layer-prefill-pruning"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
  }

  @Test
  void rejectsLlamaOnlyLayerShortcutsForGemma3() {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0);
    ModelTopology topology = new ModelTopology("gemma3", 1024, 256, 256, List.of(layer), true);
    PureJavaPlanConfiguration requested =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.STAGED_QUANTIZED_FFN_PROPERTY,
                "true",
                PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
                "true"));

    PureJavaExecutionPlan plan = ExecutionPlanner.plan(runtime("graal-jvmci"), topology, requested);

    assertThat(plan.finalLayerPrefillPruning()).isFalse();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.stagedQuantizedFfn()).isFalse();
    assertThat(plan.stagedQuantizedLayer()).isFalse();
  }

  /**
   * The planner and the decoder must agree on which architectures take the Llama-only layer
   * shortcuts. They kept separate lists: the planner excluded only gemma3, while {@code
   * LlamaForwardPass} refuses every Gemma-family architecture and Granite. Gemma 1.1 2B Q4_0 has
   * Q4_0 FFN and output projections, so the planner selected the staged quantized FFN and layer for
   * it and the decoder threw "execution plan selected Llama-only layer shortcuts for GEMMA" at load
   * -- the published artifact could not be loaded at all (architecture parity run, 2026-11-30).
   * Every architecture the decoder refuses is checked here, so a list that drifts again fails in
   * this test rather than at load.
   */
  @Test
  void neverSelectsLlamaOnlyLayerShortcutsForAnArchitectureTheDecoderRefusesThemFor() {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0);
    PureJavaPlanConfiguration requested =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.STAGED_QUANTIZED_FFN_PROPERTY,
                "true",
                PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
                "true"));
    List<DecoderArchitecture> refused =
        java.util.Arrays.stream(DecoderArchitecture.values())
            .filter(architecture -> !architecture.usesStandardLlamaLayerSemantics())
            .toList();
    assertThat(refused)
        .contains(
            DecoderArchitecture.GEMMA, DecoderArchitecture.GEMMA2, DecoderArchitecture.GRANITE);

    for (DecoderArchitecture architecture : refused) {
      ModelTopology topology =
          new ModelTopology(architecture.metadataId(), 1024, 256, 256, List.of(layer), true);

      PureJavaExecutionPlan plan =
          ExecutionPlanner.plan(runtime("graal-jvmci"), topology, requested);

      assertThat(plan.finalLayerPrefillPruning()).as(architecture.metadataId()).isFalse();
      assertThat(plan.finalLayerKvOnlyPrefill()).as(architecture.metadataId()).isFalse();
      assertThat(plan.stagedQuantizedFfn()).as(architecture.metadataId()).isFalse();
      assertThat(plan.stagedQuantizedLayer()).as(architecture.metadataId()).isFalse();
    }

    // The same request on plain Llama does select them, so the loop above is not vacuous.
    PureJavaExecutionPlan llama =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"),
            new ModelTopology("llama", 1024, 256, 256, List.of(layer), true),
            requested);
    assertThat(llama.stagedQuantizedFfn() || llama.stagedQuantizedLayer()).isTrue();
  }

  @Test
  void keepsGemma4OnOnlyTheExecutionPathsItsDecoderConsumes() {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q8_0);
    ModelTopology topology = new ModelTopology("gemma4", 8192, 2048, 2048, List.of(layer), true);
    PureJavaPlanConfiguration requested =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.BATCHED_ATTENTION_SCORES_PROPERTY,
                "true",
                PureJavaPlanConfiguration.BATCHED_ATTENTION_VALUES_PROPERTY,
                "true"));

    PureJavaExecutionPlan plan = ExecutionPlanner.plan(runtime("hotspot-c2"), topology, requested);

    assertThat(plan.groupedProjections()).isFalse();
    assertThat(plan.mixedKProjections()).isFalse();
    assertThat(plan.prefillBatchSize()).isEqualTo(1);
    assertThat(plan.finalLayerPrefillPruning()).isFalse();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.batchedAttentionScores()).isFalse();
    assertThat(plan.batchedAttentionValues()).isFalse();
    assertThat(plan.diagnostics().optimization("batched-attention-scores"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
    assertThat(plan.diagnostics().optimization("batched-attention-values"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
  }

  @Test
  void plansQ5_0BatchedPrefillFromTopology() {
    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"),
            uniformTopology(GgufTensorType.Q5_0),
            PureJavaPlanConfiguration.defaults());

    assertThat(plan.prefillBatchSize()).isEqualTo(32);
    assertThat(plan.finalLayerPrefillPruning()).isFalse();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.diagnostics().optimization("batched-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
    assertThat(plan.diagnostics().optimization("final-layer-prefill-pruning"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
  }

  @Test
  void plansQ5_0GroupingFromInjectedKernelCapabilities() {
    GgufBatchedMatrixKernel kernel =
        new GgufBatchedMatrixKernel() {
          @Override
          public boolean supports(GgufTensorType type) {
            return type == GgufTensorType.Q5_0;
          }

          @Override
          public boolean supportsDual(GgufTensorType firstType, GgufTensorType secondType) {
            return firstType == GgufTensorType.Q5_0 && secondType == GgufTensorType.Q5_0;
          }

          @Override
          public boolean supportsTriple(
              GgufTensorType firstType, GgufTensorType secondType, GgufTensorType thirdType) {
            return firstType == GgufTensorType.Q5_0
                && secondType == GgufTensorType.Q5_0
                && thirdType == GgufTensorType.Q5_0;
          }

          @Override
          public void multiply(
              float[] output,
              float[] input,
              MemorySegment weights,
              GgufTensorType type,
              int batchSize,
              int rows,
              int cols) {
            throw new AssertionError("planning must not execute the kernel");
          }
        };

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"),
            uniformTopology(GgufTensorType.Q5_0),
            PureJavaPlanConfiguration.defaults(),
            kernel);

    assertThat(plan.groupedProjections()).isTrue();
    assertThat(plan.injectedGroupedProjections()).isTrue();
    assertThat(plan.diagnostics().optimization("grouped-projections"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("qkv", "grouped")
                  .containsEntry("gate-up", "grouped")
                  .containsEntry("implementation", "custom");
            });
  }

  @Test
  void selectsShortPairwiseOnlyForEligibleQ4ModelsAndRuntimes() {
    PureJavaPlanConfiguration configuration =
        new PureJavaPlanConfiguration(
            true,
            true,
            GgufQ4Kernel.SHORT_PAIRWISE,
            GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
            32,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            GgufQ8BlockMajorKernel.SCATTERED,
            false,
            PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q4_0), configuration);

    assertThat(plan.q4Kernel()).isEqualTo(GgufQ4Kernel.SHORT_PAIRWISE);
    assertThat(plan.diagnostics().optimization("q4-kernel"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
  }

  @Test
  void selectsUnsignedPairwiseForCapableGraalRuntime() {
    PureJavaPlanConfiguration configuration =
        new PureJavaPlanConfiguration(
            true,
            true,
            GgufQ4Kernel.UNSIGNED_PAIRWISE,
            GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
            32,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            GgufQ8BlockMajorKernel.SCATTERED,
            false,
            PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q4_0), configuration);

    assertThat(plan.q4Kernel()).isEqualTo(GgufQ4Kernel.UNSIGNED_PAIRWISE);
    assertThat(plan.diagnostics().optimization("q4-kernel"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("requested", "unsigned-pairwise")
                  .containsEntry("compiler", "graal-jvmci")
                  .containsEntry("java-feature", "25");
            });
  }

  @Test
  void selectsUnsignedPairwiseForAnyRuntimeWithTheRequiredVectorCapability() {
    PureJavaPlanConfiguration configuration =
        new PureJavaPlanConfiguration(
            true,
            true,
            GgufQ4Kernel.UNSIGNED_PAIRWISE,
            GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
            32,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            GgufQ8BlockMajorKernel.SCATTERED,
            false,
            PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), uniformTopology(GgufTensorType.Q4_0), configuration);

    assertThat(plan.q4Kernel()).isEqualTo(GgufQ4Kernel.UNSIGNED_PAIRWISE);
    assertThat(plan.diagnostics().optimization("q4-kernel"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
  }

  @Test
  void rejectsManuallyConstructedUnsignedPairwisePlanWithoutVectorCapability() {
    RuntimeFingerprint runtime =
        new RuntimeFingerprint(
            "25.0.3",
            "OpenJDK 64-Bit Server VM",
            "Eclipse Adoptium",
            "25.0.3+9",
            "hotspot-c2",
            "Linux",
            "amd64",
            128,
            8);
    ModelTopology topology = uniformTopology(GgufTensorType.Q4_0);
    PureJavaExecutionPlan valid =
        ExecutionPlanner.plan(runtime, topology, PureJavaPlanConfiguration.defaults());

    assertThatThrownBy(
            () ->
                new PureJavaExecutionPlan(
                    runtime,
                    topology,
                    valid.groupedProjections(),
                    valid.injectedGroupedProjections(),
                    valid.mixedKProjections(),
                    GgufQ4Kernel.UNSIGNED_PAIRWISE,
                    GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
                    valid.prefillBatchSize(),
                    valid.finalLayerPrefillPruning(),
                    valid.finalLayerKvOnlyPrefill(),
                    valid.batchedAttentionScores(),
                    valid.batchedAttentionValues(),
                    false,
                    valid.stagedQuantizedFfn(),
                    valid.stagedQuantizedLayer(),
                    valid.blockMajorQ8Activations(),
                    valid.q8BlockMajorKernel(),
                    valid.parallelQ8FfnPreparation(),
                    valid.diagnostics()))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("execution plan runtime");
  }

  @Test
  void fallsBackToWidenedWhenTheRuntimeCannotExecuteShortPairwise() {
    RuntimeFingerprint runtime =
        new RuntimeFingerprint(
            "25.0.3",
            "OpenJDK 64-Bit Server VM",
            "Eclipse Adoptium",
            "25.0.3+9",
            "hotspot-c2",
            "Linux",
            "amd64",
            128,
            8);
    PureJavaPlanConfiguration configuration =
        new PureJavaPlanConfiguration(
            true,
            true,
            GgufQ4Kernel.SHORT_PAIRWISE,
            GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
            32,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            GgufQ8BlockMajorKernel.SCATTERED,
            false,
            PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(runtime, uniformTopology(GgufTensorType.Q4_0), configuration);

    assertThat(plan.q4Kernel()).isEqualTo(GgufQ4Kernel.WIDENED);
    assertThat(plan.diagnostics().optimization("q4-kernel"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
  }

  @Test
  void plansTheMixedKQuantProjectionKernelOnlyForEligibleLayers() {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q6_K,
            GgufTensorType.Q6_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q6_K);
    ModelTopology topology = new ModelTopology("minicpm", 1024, 256, 256, List.of(layer), true);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), topology, PureJavaPlanConfiguration.defaults());

    assertThat(plan.groupedProjections()).isTrue();
    assertThat(plan.mixedKProjections()).isTrue();
    assertThat(plan.finalLayerPrefillPruning()).isFalse();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.diagnostics().optimization("grouped-projections"))
        .hasValueSatisfying(
            decision ->
                assertThat(decision.settings())
                    .containsEntry("qkv", "grouped")
                    .containsEntry("gate-up", "grouped"));
    assertThat(plan.diagnostics().optimization("mixed-k-projections"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("eligible-layers", "1")
                  .containsEntry("formats", "Q4_K,Q4_K,Q6_K");
            });
    assertThat(plan.diagnostics().optimization("final-layer-prefill-pruning"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
  }

  @Test
  void explicitOverrideDisablesOnlyTheMixedKQuantProjectionKernel() {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q6_K,
            GgufTensorType.Q6_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q4_K,
            GgufTensorType.Q6_K);
    ModelTopology topology = new ModelTopology("minicpm", 1024, 256, 256, List.of(layer), true);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"),
            topology,
            new PureJavaPlanConfiguration(
                true,
                false,
                GgufQ4Kernel.WIDENED,
                GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
                32,
                true,
                true,
                false,
                false,
                false,
                false,
                false,
                false,
                GgufQ8BlockMajorKernel.SCATTERED,
                false,
                PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT));

    assertThat(plan.groupedProjections()).isTrue();
    assertThat(plan.mixedKProjections()).isFalse();
    assertThat(plan.diagnostics().optimization("mixed-k-projections"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED));
  }

  @Test
  void explicitOverridesDisableOtherwiseEligibleOptimizations() {
    PureJavaPlanConfiguration configuration =
        new PureJavaPlanConfiguration(
            false,
            true,
            GgufQ4Kernel.WIDENED,
            GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
            1,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            GgufQ8BlockMajorKernel.SCATTERED,
            false,
            PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), uniformTopology(GgufTensorType.Q4_0), configuration);

    assertThat(plan.groupedProjections()).isFalse();
    assertThat(plan.prefillBatchSize()).isEqualTo(1);
    assertThat(plan.finalLayerPrefillPruning()).isFalse();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.diagnostics().optimization("grouped-projections"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED));
    assertThat(plan.diagnostics().optimization("batched-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED));
    assertThat(plan.diagnostics().optimization("final-layer-prefill-pruning"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED));
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED));
  }

  @Test
  void explicitOverrideKeepsFinalFfnPruningWhileDisablingKvOnlyPrefill() {
    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"),
            uniformTopology(GgufTensorType.Q4_0),
            new PureJavaPlanConfiguration(
                true,
                true,
                GgufQ4Kernel.WIDENED,
                GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
                32,
                true,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                GgufQ8BlockMajorKernel.SCATTERED,
                false,
                PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT));

    assertThat(plan.finalLayerPrefillPruning()).isTrue();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.diagnostics().optimization("final-layer-prefill-pruning"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED));
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED));
  }

  @Test
  void kvOnlyPrefillRequiresFinalFfnPruning() {
    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"),
            uniformTopology(GgufTensorType.Q4_0),
            new PureJavaPlanConfiguration(
                true,
                true,
                GgufQ4Kernel.WIDENED,
                GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
                32,
                false,
                true,
                false,
                false,
                false,
                false,
                false,
                false,
                GgufQ8BlockMajorKernel.SCATTERED,
                false,
                PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT));

    assertThat(plan.finalLayerPrefillPruning()).isFalse();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED));
  }

  @Test
  void kvOnlyPrefillRejectsAnUngatedFinalAttentionLayout() {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0);
    ModelTopology topology = new ModelTopology("llama", 1024, 128, 128, List.of(layer), true);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), topology, PureJavaPlanConfiguration.defaults());

    assertThat(plan.finalLayerPrefillPruning()).isTrue();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED);
              assertThat(decision.settings()).containsEntry("formats", "Q4_0,Q4_0,Q4_0,Q8_0");
            });
  }

  @Test
  void kvOnlyPrefillRejectsAnUngatedCrossFormatFinalLayer() {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q8_0);
    ModelTopology topology = new ModelTopology("llama", 1024, 128, 128, List.of(layer), true);

    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), topology, PureJavaPlanConfiguration.defaults());

    assertThat(plan.finalLayerPrefillPruning()).isTrue();
    assertThat(plan.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(plan.diagnostics().optimization("final-layer-kv-only-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
  }

  @Test
  void unsupportedTensorTopologyUsesConservativeFallbacks() {
    PureJavaExecutionPlan plan =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"),
            uniformTopology(GgufTensorType.F32),
            PureJavaPlanConfiguration.defaults());

    assertThat(plan.groupedProjections()).isFalse();
    assertThat(plan.prefillBatchSize()).isEqualTo(1);
    assertThat(plan.diagnostics().optimization("grouped-projections"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
    assertThat(plan.diagnostics().optimization("batched-prefill"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
  }

  @Test
  void enablesStagedQuantizedFfnOnlyForEligiblePersistentBatchedPlans() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(), Map.of(PureJavaPlanConfiguration.STAGED_QUANTIZED_FFN_PROPERTY, "true"));

    PureJavaExecutionPlan enabled =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q4_0), recommended);

    assertThat(enabled.stagedQuantizedFfn()).isTrue();
    assertThat(enabled.diagnostics().optimization("staged-quantized-ffn"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("eligible-layers", "1")
                  .containsEntry("stages", "2");
            });

    PureJavaExecutionPlan q8 =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q8_0), recommended);
    assertThat(q8.stagedQuantizedFfn()).isTrue();

    PureJavaExecutionPlan unsupported =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q5_0), recommended);
    assertThat(unsupported.stagedQuantizedFfn()).isFalse();
    assertThat(unsupported.diagnostics().optimization("staged-quantized-ffn"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
    assertThat(PureJavaPlanConfiguration.defaults().stagedQuantizedFfn()).isTrue();
  }

  @Test
  void enablesStagedQuantizedLayerOnlyForEligiblePersistentBatchedPlans() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(), Map.of(PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY, "true"));

    PureJavaExecutionPlan enabled =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q4_0), recommended);

    assertThat(enabled.stagedQuantizedLayer()).isTrue();
    assertThat(enabled.diagnostics().optimization("staged-quantized-layer"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("eligible-layers", "1")
                  .containsEntry("stages", "7");
            });

    PureJavaExecutionPlan q8 =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q8_0), recommended);
    assertThat(q8.stagedQuantizedLayer()).isTrue();

    PureJavaExecutionPlan unsupported =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q5_0), recommended);
    assertThat(unsupported.stagedQuantizedLayer()).isFalse();
    assertThat(unsupported.diagnostics().optimization("staged-quantized-layer"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));

    ModelTopology.LayerTopology q8Output =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q4_0);
    PureJavaExecutionPlan mixed =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"),
            new ModelTopology("llama", 1024, 128, 128, List.of(q8Output), true),
            recommended);
    assertThat(mixed.stagedQuantizedLayer()).isTrue();
    assertThat(mixed.topology().stagedQuantizedFfnLayers()).isEqualTo(1);
    assertThat(PureJavaPlanConfiguration.defaults().stagedQuantizedLayer()).isTrue();
  }

  @Test
  void enablesBlockMajorActivationsOnlyForRequestedStagedQ8Prefill() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
                "true",
                PureJavaPlanConfiguration.BLOCK_MAJOR_Q8_ACTIVATIONS_PROPERTY,
                "true"));

    PureJavaExecutionPlan q8 =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q8_0), recommended);

    assertThat(q8.blockMajorQ8Activations()).isTrue();
    assertThat(q8.diagnostics().optimization("block-major-q8-activations"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("layout", "block-major-bytes")
                  .containsEntry("prefill-batch-size", "32");
            });

    PureJavaExecutionPlan q4 =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q4_0), recommended);
    assertThat(q4.blockMajorQ8Activations()).isFalse();
    assertThat(PureJavaPlanConfiguration.defaults().blockMajorQ8Activations()).isTrue();
  }

  @Test
  void selectsRowAccumulatedQ8KernelOnlyForRequestedGraalStagedBlockMajorPrefill() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
                "true",
                PureJavaPlanConfiguration.BLOCK_MAJOR_Q8_ACTIVATIONS_PROPERTY,
                "true",
                PureJavaPlanConfiguration.Q8_BLOCK_MAJOR_KERNEL_PROPERTY,
                "row-accumulated"));

    PureJavaExecutionPlan graal =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q8_0), recommended);

    assertThat(graal.q8BlockMajorKernel()).isEqualTo(GgufQ8BlockMajorKernel.ROW_ACCUMULATED);
    assertThat(graal.diagnostics().optimization("q8-block-major-kernel"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("kernel", "row-accumulated")
                  .containsEntry("compiler", "graal-jvmci");
            });

    PureJavaExecutionPlan hotspot =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), uniformTopology(GgufTensorType.Q8_0), recommended);
    assertThat(hotspot.q8BlockMajorKernel()).isEqualTo(GgufQ8BlockMajorKernel.SCATTERED);
    assertThat(hotspot.diagnostics().optimization("q8-block-major-kernel"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED);
              assertThat(decision.reason()).contains("Graal JVMCI");
            });

    PureJavaExecutionPlan q4 =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q4_0), recommended);
    assertThat(q4.q8BlockMajorKernel()).isEqualTo(GgufQ8BlockMajorKernel.SCATTERED);
    assertThat(PureJavaPlanConfiguration.defaults().q8BlockMajorKernel())
        .isEqualTo(GgufQ8BlockMajorKernel.SCATTERED);
  }

  @Test
  void parsesTypedQ8BlockMajorKernelSelection() {
    assertThat(PureJavaPlanConfiguration.q8BlockMajorKernel(null))
        .isEqualTo(GgufQ8BlockMajorKernel.SCATTERED);
    assertThat(PureJavaPlanConfiguration.q8BlockMajorKernel("row-accumulated"))
        .isEqualTo(GgufQ8BlockMajorKernel.ROW_ACCUMULATED);
    assertThat(PureJavaPlanConfiguration.q8BlockMajorKernel("float-lane-accumulated"))
        .isEqualTo(GgufQ8BlockMajorKernel.FLOAT_LANE_ACCUMULATED);
  }

  @Test
  void selectsTwoQueryQ6KernelOnlyForTheMeasuredVectorEnvelope() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(PureJavaPlanConfiguration.Q6_BATCHED_KERNEL_PROPERTY, "two-query-block"));

    PureJavaExecutionPlan selected =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), uniformTopology(GgufTensorType.Q6_K), recommended);

    assertThat(selected.q6BatchedKernel()).isEqualTo(GgufQ6BatchedKernel.TWO_QUERY_BLOCK);
    assertThat(selected.diagnostics().optimization("q6-batched-kernel"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("requested-kernel", "two-query-block")
                  .containsEntry("kernel", "two-query-block")
                  .containsEntry("active-vector-bits", "256");
            });

    PureJavaExecutionPlan narrow =
        ExecutionPlanner.plan(
            runtime("hotspot-c2", true, 8, 128), uniformTopology(GgufTensorType.Q6_K), recommended);
    assertThat(narrow.q6BatchedKernel()).isEqualTo(GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
    assertThat(narrow.diagnostics().optimization("q6-batched-kernel"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));

    PureJavaExecutionPlan arm =
        ExecutionPlanner.plan(
            runtime("hotspot-c2", true, 8, 256, "aarch64"),
            uniformTopology(GgufTensorType.Q6_K),
            recommended);
    assertThat(arm.q6BatchedKernel()).isEqualTo(GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
    assertThat(arm.diagnostics().optimization("q6-batched-kernel"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED);
              assertThat(decision.reason()).contains("x86");
            });

    PureJavaExecutionPlan absent =
        ExecutionPlanner.plan(
            runtime("hotspot-c2"), uniformTopology(GgufTensorType.Q4_K), recommended);
    assertThat(absent.q6BatchedKernel()).isEqualTo(GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
  }

  @Test
  void parsesTypedQ6BatchedKernelSelection() {
    assertThat(PureJavaPlanConfiguration.q6BatchedKernel(null))
        .isEqualTo(GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
    assertThat(PureJavaPlanConfiguration.q6BatchedKernel("one-query-block"))
        .isEqualTo(GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
    assertThat(PureJavaPlanConfiguration.q6BatchedKernel("two-query-block"))
        .isEqualTo(GgufQ6BatchedKernel.TWO_QUERY_BLOCK);
    assertThatThrownBy(() -> PureJavaPlanConfiguration.q6BatchedKernel("fastest"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.q6BatchedKernel");
  }

  @Test
  void selectsFloatLaneQ8KernelOnlyForAnExact256BitGraalRuntime() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
                "true",
                PureJavaPlanConfiguration.BLOCK_MAJOR_Q8_ACTIVATIONS_PROPERTY,
                "true",
                PureJavaPlanConfiguration.Q8_BLOCK_MAJOR_KERNEL_PROPERTY,
                "float-lane-accumulated"));

    PureJavaExecutionPlan selected =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q8_0), recommended);

    assertThat(selected.q8BlockMajorKernel())
        .isEqualTo(GgufQ8BlockMajorKernel.FLOAT_LANE_ACCUMULATED);
    assertThat(selected.diagnostics().optimization("q8-block-major-kernel"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("requested-kernel", "float-lane-accumulated")
                  .containsEntry("kernel", "float-lane-accumulated")
                  .containsEntry("active-vector-bits", "256");
            });

    PureJavaExecutionPlan wider =
        ExecutionPlanner.plan(
            runtime("graal-jvmci", true, 8, 512),
            uniformTopology(GgufTensorType.Q8_0),
            recommended);
    assertThat(wider.q8BlockMajorKernel()).isEqualTo(GgufQ8BlockMajorKernel.SCATTERED);
    assertThat(wider.diagnostics().optimization("q8-block-major-kernel"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED);
              assertThat(decision.reason()).contains("256-bit");
            });
  }

  @Test
  void enablesParallelQ8FfnPreparationOnlyForRequestedAllQ8StagedBlockMajorLayers() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
                "true",
                PureJavaPlanConfiguration.BLOCK_MAJOR_Q8_ACTIVATIONS_PROPERTY,
                "true",
                PureJavaPlanConfiguration.PARALLEL_Q8_FFN_PREPARATION_PROPERTY,
                "true"));

    PureJavaExecutionPlan q8 =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q8_0), recommended);

    assertThat(q8.parallelQ8FfnPreparation()).isTrue();
    assertThat(q8.diagnostics().optimization("parallel-q8-ffn-preparation"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.ENABLED);
              assertThat(decision.settings())
                  .containsEntry("partition", "batch-rows")
                  .containsEntry("partitions", "8")
                  .containsEntry("eligible-layers", "1");
            });

    PureJavaExecutionPlan singleParticipant =
        ExecutionPlanner.plan(
            runtime("graal-jvmci", true, 1), uniformTopology(GgufTensorType.Q8_0), recommended);
    assertThat(singleParticipant.parallelQ8FfnPreparation()).isFalse();
    assertThat(singleParticipant.diagnostics().optimization("parallel-q8-ffn-preparation"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED);
              assertThat(decision.reason()).contains("at least two GGUF participants");
              assertThat(decision.settings()).containsEntry("partitions", "1");
            });

    PureJavaExecutionPlan q4 =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q4_0), recommended);
    assertThat(q4.parallelQ8FfnPreparation()).isFalse();
    assertThat(q4.diagnostics().optimization("parallel-q8-ffn-preparation"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));

    ModelTopology.LayerTopology mixedFfnInput =
        new ModelTopology.LayerTopology(
            GgufTensorType.Q8_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q8_0,
            GgufTensorType.Q4_0,
            GgufTensorType.Q8_0);
    PureJavaExecutionPlan mixed =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"),
            new ModelTopology("llama", 1024, 128, 128, List.of(mixedFfnInput), true),
            recommended);
    assertThat(mixed.stagedQuantizedLayer()).isTrue();
    assertThat(mixed.blockMajorQ8Activations()).isTrue();
    assertThat(mixed.parallelQ8FfnPreparation()).isFalse();

    PureJavaPlanConfiguration withoutBlockMajor =
        PureJavaPlanConfiguration.from(
            Map.of(),
            Map.of(
                PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY,
                "true",
                PureJavaPlanConfiguration.PARALLEL_Q8_FFN_PREPARATION_PROPERTY,
                "true",
                // Block-major activations are enabled when unset now, so withholding this arm's
                // prerequisite takes an explicit false rather than an omission.
                PureJavaPlanConfiguration.BLOCK_MAJOR_Q8_ACTIVATIONS_PROPERTY,
                "false"));
    PureJavaExecutionPlan packed =
        ExecutionPlanner.plan(
            runtime("graal-jvmci"), uniformTopology(GgufTensorType.Q8_0), withoutBlockMajor);
    assertThat(packed.parallelQ8FfnPreparation()).isFalse();
    assertThat(packed.diagnostics().optimization("parallel-q8-ffn-preparation"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED);
              assertThat(decision.reason()).contains("block-major Q8 activations");
            });
    assertThat(PureJavaPlanConfiguration.defaults().parallelQ8FfnPreparation()).isTrue();
  }

  @Test
  void rejectsStagedQuantizedFfnWhenParallelExecutionOrWeightSharingIsUnavailable() {
    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(
            Map.of(), Map.of(PureJavaPlanConfiguration.STAGED_QUANTIZED_FFN_PROPERTY, "true"));

    PureJavaExecutionPlan parallelDisabled =
        ExecutionPlanner.plan(
            runtime("graal-jvmci", false), uniformTopology(GgufTensorType.Q4_0), recommended);
    assertThat(parallelDisabled.stagedQuantizedFfn()).isFalse();
    assertThat(parallelDisabled.diagnostics().optimization("staged-quantized-ffn"))
        .hasValueSatisfying(
            decision -> {
              assertThat(decision.status()).isEqualTo(OptimizationStatus.DISABLED);
              assertThat(decision.reason()).contains("parallel GGUF execution");
            });

    ModelTopology confined =
        new ModelTopology(
            "llama", 1024, 128, 128, uniformTopology(GgufTensorType.Q4_0).layers(), false);
    PureJavaExecutionPlan weightsNotShareable =
        ExecutionPlanner.plan(runtime("graal-jvmci"), confined, recommended);
    assertThat(weightsNotShareable.stagedQuantizedFfn()).isFalse();
    assertThat(weightsNotShareable.diagnostics().optimization("staged-quantized-ffn"))
        .hasValueSatisfying(
            decision -> assertThat(decision.status()).isEqualTo(OptimizationStatus.UNSUPPORTED));
  }

  @Test
  void runtimeClassificationIsPropertyBasedAndDoesNotBenchmarkAtStartup() {
    RuntimeFingerprint graal =
        RuntimeFingerprint.from(
            Map.of(
                "java.version", "25.0.3",
                "java.vm.name", "OpenJDK 64-Bit Server VM",
                "java.vm.vendor", "GraalVM Community",
                "java.vm.version", "25.0.3+9-jvmci-25.1-b19",
                "java.runtime.name", "OpenJDK Runtime Environment GraalVM CE",
                "os.name", "Linux",
                "os.arch", "amd64",
                "models.runtime.cpuModel", "AMD EPYC-Milan Processor"),
            256,
            8);

    assertThat(graal.compiler()).isEqualTo("graal-jvmci");
    assertThat(graal.vectorBits()).isEqualTo(256);
    assertThat(graal.processors()).isEqualTo(8);
    assertThat(graal.asEnvironment())
        .containsEntry("architecture", "amd64")
        .containsEntry("java-feature", "25")
        .containsEntry("compiler", "graal-jvmci")
        .containsEntry("cpu-model", "AMD EPYC-Milan Processor")
        .containsEntry("vm-version", "25.0.3+9-jvmci-25.1-b19");
  }

  @Test
  void invalidConfigurationIsRejectedWithoutAStartupProbe() {
    assertThatThrownBy(
            () ->
                new PureJavaPlanConfiguration(
                    true,
                    true,
                    GgufQ4Kernel.WIDENED,
                    GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
                    0,
                    true,
                    true,
                    false,
                    false,
                    false,
                    false,
                    false,
                    false,
                    GgufQ8BlockMajorKernel.SCATTERED,
                    false,
                    PureJavaPlanConfiguration.MODEL_MAXIMUM_CONTEXT))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.prefillBatchSize");
    assertThatThrownBy(() -> PureJavaPlanConfiguration.groupedProjections("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.groupedProjections");
    assertThatThrownBy(() -> PureJavaPlanConfiguration.mixedKProjections("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.mixedKProjections");
    assertThat(PureJavaPlanConfiguration.mixedKProjections(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.mixedKProjections("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.prefillBatchSize("many"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.prefillBatchSize");
    assertThatThrownBy(() -> PureJavaPlanConfiguration.prefillBatchSize("0"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.prefillBatchSize");
    assertThat(PureJavaPlanConfiguration.prefillBatchSize(null)).isEqualTo(32);
    assertThat(PureJavaPlanConfiguration.prefillBatchSize("16")).isEqualTo(16);
    assertThatThrownBy(() -> PureJavaPlanConfiguration.finalLayerPrefillPruning("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.finalLayerPrefillPruning");
    assertThat(PureJavaPlanConfiguration.finalLayerPrefillPruning(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.finalLayerPrefillPruning("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.finalLayerKvOnlyPrefill("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.finalLayerKvOnlyPrefill");
    assertThat(PureJavaPlanConfiguration.finalLayerKvOnlyPrefill(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.finalLayerKvOnlyPrefill("false")).isFalse();
    // Unset means enabled since 2026-10-08: measured byte-identical either way, so the faster
    // route is free. See the resolver's javadoc for the artifacts and backends.
    assertThat(PureJavaPlanConfiguration.batchedAttentionValues(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.batchedAttentionValues("true")).isTrue();
    assertThat(PureJavaPlanConfiguration.batchedAttentionValues("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.batchedAttentionValues("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.batchedAttentionValues");
    // Unset means enabled since 2026-10-08: measured byte-identical either way, so the faster
    // route is free. See the resolver's javadoc for the artifacts and backends.
    assertThat(PureJavaPlanConfiguration.batchedAttentionScores(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.batchedAttentionScores("true")).isTrue();
    assertThat(PureJavaPlanConfiguration.batchedAttentionScores("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.batchedAttentionScores("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.batchedAttentionScores");
    // Unset means enabled since 2026-10-08: measured byte-identical either way, so the faster
    // route is free. See the resolver's javadoc for the artifacts and backends.
    assertThat(PureJavaPlanConfiguration.stagedQuantizedFfn(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.stagedQuantizedFfn("true")).isTrue();
    assertThat(PureJavaPlanConfiguration.stagedQuantizedFfn("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.stagedQuantizedFfn("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.stagedQuantizedFfn");
    // Unset means enabled since 2026-10-08: measured byte-identical either way, so the faster
    // route is free. See the resolver's javadoc for the artifacts and backends.
    assertThat(PureJavaPlanConfiguration.stagedQuantizedLayer(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.stagedQuantizedLayer("true")).isTrue();
    assertThat(PureJavaPlanConfiguration.stagedQuantizedLayer("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.stagedQuantizedLayer("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.stagedQuantizedLayer");
    // Unset means enabled since 2026-10-08: measured byte-identical either way, so the faster
    // route is free. See the resolver's javadoc for the artifacts and backends.
    assertThat(PureJavaPlanConfiguration.blockMajorQ8Activations(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.blockMajorQ8Activations("true")).isTrue();
    assertThat(PureJavaPlanConfiguration.blockMajorQ8Activations("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.blockMajorQ8Activations("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.blockMajorQ8Activations");
    assertThat(PureJavaPlanConfiguration.q8BlockMajorKernel(null))
        .isEqualTo(GgufQ8BlockMajorKernel.SCATTERED);
    assertThat(PureJavaPlanConfiguration.q8BlockMajorKernel("row-accumulated"))
        .isEqualTo(GgufQ8BlockMajorKernel.ROW_ACCUMULATED);
    assertThatThrownBy(() -> PureJavaPlanConfiguration.q8BlockMajorKernel("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.q8BlockMajorKernel");
    // Unset means enabled since 2026-10-08: measured byte-identical either way, so the faster
    // route is free. See the resolver's javadoc for the artifacts and backends.
    assertThat(PureJavaPlanConfiguration.parallelQ8FfnPreparation(null)).isTrue();
    assertThat(PureJavaPlanConfiguration.parallelQ8FfnPreparation("true")).isTrue();
    assertThat(PureJavaPlanConfiguration.parallelQ8FfnPreparation("false")).isFalse();
    assertThatThrownBy(() -> PureJavaPlanConfiguration.parallelQ8FfnPreparation("sometimes"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.parallelQ8FfnPreparation");
    assertThat(PureJavaPlanConfiguration.q4Kernel(null)).isEqualTo(GgufQ4Kernel.WIDENED);
    assertThat(PureJavaPlanConfiguration.q4Kernel("short-pairwise"))
        .isEqualTo(GgufQ4Kernel.SHORT_PAIRWISE);
    assertThat(PureJavaPlanConfiguration.q4Kernel("unsigned-pairwise"))
        .isEqualTo(GgufQ4Kernel.UNSIGNED_PAIRWISE);
    assertThat(PureJavaPlanConfiguration.q4Kernel("widened")).isEqualTo(GgufQ4Kernel.WIDENED);
    assertThatThrownBy(() -> PureJavaPlanConfiguration.q4Kernel("fastest"))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.q4Kernel");
    assertThatThrownBy(() -> PureJavaPlanConfiguration.q4Kernel(" "))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("models.purejava.q4Kernel");
  }

  @Test
  void modelRecommendationsConfigureThePlanAndDeploymentSettingsTakePrecedence() {
    Map<String, String> recommendations =
        Map.ofEntries(
            Map.entry(PureJavaPlanConfiguration.GROUPED_PROJECTIONS_PROPERTY, "false"),
            Map.entry(PureJavaPlanConfiguration.MIXED_K_PROJECTIONS_PROPERTY, "false"),
            Map.entry(PureJavaPlanConfiguration.Q4_KERNEL_PROPERTY, "short-pairwise"),
            Map.entry(PureJavaPlanConfiguration.Q6_BATCHED_KERNEL_PROPERTY, "two-query-block"),
            Map.entry(PureJavaPlanConfiguration.PREFILL_BATCH_SIZE_PROPERTY, "16"),
            Map.entry(PureJavaPlanConfiguration.FINAL_LAYER_PREFILL_PRUNING_PROPERTY, "false"),
            Map.entry(PureJavaPlanConfiguration.FINAL_LAYER_KV_ONLY_PREFILL_PROPERTY, "false"),
            Map.entry(PureJavaPlanConfiguration.BATCHED_ATTENTION_VALUES_PROPERTY, "true"),
            Map.entry(PureJavaPlanConfiguration.BATCHED_ATTENTION_SCORES_PROPERTY, "true"),
            Map.entry(PureJavaPlanConfiguration.STAGED_QUANTIZED_FFN_PROPERTY, "true"),
            Map.entry(PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY, "true"),
            Map.entry(PureJavaPlanConfiguration.BLOCK_MAJOR_Q8_ACTIVATIONS_PROPERTY, "true"),
            Map.entry(PureJavaPlanConfiguration.Q8_BLOCK_MAJOR_KERNEL_PROPERTY, "row-accumulated"),
            Map.entry(PureJavaPlanConfiguration.PARALLEL_Q8_FFN_PREPARATION_PROPERTY, "true"));

    PureJavaPlanConfiguration recommended =
        PureJavaPlanConfiguration.from(Map.of(), recommendations);

    assertThat(recommended.groupedProjections()).isFalse();
    assertThat(recommended.mixedKProjections()).isFalse();
    assertThat(recommended.q4Kernel()).isEqualTo(GgufQ4Kernel.SHORT_PAIRWISE);
    assertThat(recommended.q6BatchedKernel()).isEqualTo(GgufQ6BatchedKernel.TWO_QUERY_BLOCK);
    assertThat(recommended.prefillBatchSize()).isEqualTo(16);
    assertThat(recommended.finalLayerPrefillPruning()).isFalse();
    assertThat(recommended.finalLayerKvOnlyPrefill()).isFalse();
    assertThat(recommended.batchedAttentionValues()).isTrue();
    assertThat(recommended.batchedAttentionScores()).isTrue();
    assertThat(recommended.stagedQuantizedFfn()).isTrue();
    assertThat(recommended.stagedQuantizedLayer()).isTrue();
    assertThat(recommended.blockMajorQ8Activations()).isTrue();
    assertThat(recommended.q8BlockMajorKernel()).isEqualTo(GgufQ8BlockMajorKernel.ROW_ACCUMULATED);
    assertThat(recommended.parallelQ8FfnPreparation()).isTrue();

    PureJavaPlanConfiguration overridden =
        PureJavaPlanConfiguration.from(
            Map.ofEntries(
                Map.entry(PureJavaPlanConfiguration.MIXED_K_PROJECTIONS_PROPERTY, "true"),
                Map.entry(PureJavaPlanConfiguration.Q4_KERNEL_PROPERTY, "widened"),
                Map.entry(PureJavaPlanConfiguration.Q6_BATCHED_KERNEL_PROPERTY, "one-query-block"),
                Map.entry(PureJavaPlanConfiguration.BATCHED_ATTENTION_VALUES_PROPERTY, "false"),
                Map.entry(PureJavaPlanConfiguration.BATCHED_ATTENTION_SCORES_PROPERTY, "false"),
                Map.entry(PureJavaPlanConfiguration.STAGED_QUANTIZED_FFN_PROPERTY, "false"),
                Map.entry(PureJavaPlanConfiguration.STAGED_QUANTIZED_LAYER_PROPERTY, "false"),
                Map.entry(PureJavaPlanConfiguration.BLOCK_MAJOR_Q8_ACTIVATIONS_PROPERTY, "false"),
                Map.entry(PureJavaPlanConfiguration.Q8_BLOCK_MAJOR_KERNEL_PROPERTY, "scattered"),
                Map.entry(PureJavaPlanConfiguration.PARALLEL_Q8_FFN_PREPARATION_PROPERTY, "false")),
            recommendations);

    assertThat(overridden.mixedKProjections()).isTrue();
    assertThat(overridden.q4Kernel()).isEqualTo(GgufQ4Kernel.WIDENED);
    assertThat(overridden.q6BatchedKernel()).isEqualTo(GgufQ6BatchedKernel.ONE_QUERY_BLOCK);
    assertThat(overridden.batchedAttentionValues()).isFalse();
    assertThat(overridden.batchedAttentionScores()).isFalse();
    assertThat(overridden.stagedQuantizedFfn()).isFalse();
    assertThat(overridden.stagedQuantizedLayer()).isFalse();
    assertThat(overridden.blockMajorQ8Activations()).isFalse();
    assertThat(overridden.q8BlockMajorKernel()).isEqualTo(GgufQ8BlockMajorKernel.SCATTERED);
    assertThat(overridden.parallelQ8FfnPreparation()).isFalse();
    assertThatThrownBy(
            () ->
                PureJavaPlanConfiguration.from(
                    Map.of(), Map.of("models.purejava.unrecognized", "true")))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("Unsupported pure-Java recommendation");
    assertThatThrownBy(
            () ->
                PureJavaPlanConfiguration.from(
                    Map.of("models.purejava.misspelled", "true"), Map.of()))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("Unsupported pure-Java deployment setting");
  }

  @Test
  void equivalentInputsAlwaysProduceEqualPlans() {
    RuntimeFingerprint runtime = runtime("hotspot-c2");
    ModelTopology topology = uniformTopology(GgufTensorType.Q4_K);
    PureJavaPlanConfiguration configuration = PureJavaPlanConfiguration.defaults();

    assertThat(ExecutionPlanner.plan(runtime, topology, configuration))
        .isEqualTo(ExecutionPlanner.plan(runtime, topology, configuration));
  }

  @Test
  void rejectsAPlanThatContradictsItsTensorTopology() {
    RuntimeFingerprint runtime = runtime("hotspot-c2");
    ModelTopology unsupported = uniformTopology(GgufTensorType.F32);
    PureJavaExecutionPlan valid =
        ExecutionPlanner.plan(runtime, unsupported, PureJavaPlanConfiguration.defaults());

    assertThatThrownBy(
            () ->
                new PureJavaExecutionPlan(
                    runtime,
                    unsupported,
                    true,
                    false,
                    false,
                    GgufQ4Kernel.WIDENED,
                    GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
                    32,
                    true,
                    true,
                    false,
                    false,
                    false,
                    false,
                    false,
                    false,
                    GgufQ8BlockMajorKernel.SCATTERED,
                    false,
                    valid.diagnostics()))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("topology");
  }

  @Test
  void rejectsKvOnlyPrefillWithoutFinalFfnPruning() {
    RuntimeFingerprint runtime = runtime("hotspot-c2");
    ModelTopology topology = uniformTopology(GgufTensorType.Q4_0);
    PureJavaExecutionPlan valid =
        ExecutionPlanner.plan(runtime, topology, PureJavaPlanConfiguration.defaults());

    assertThatThrownBy(
            () ->
                new PureJavaExecutionPlan(
                    runtime,
                    topology,
                    true,
                    false,
                    false,
                    GgufQ4Kernel.WIDENED,
                    GgufQ6BatchedKernel.ONE_QUERY_BLOCK,
                    32,
                    false,
                    true,
                    false,
                    false,
                    false,
                    false,
                    false,
                    false,
                    GgufQ8BlockMajorKernel.SCATTERED,
                    false,
                    valid.diagnostics()))
        .isInstanceOf(IllegalArgumentException.class)
        .hasMessageContaining("K/V-only");
  }

  private static RuntimeFingerprint runtime(String compiler) {
    return runtime(compiler, true);
  }

  private static RuntimeFingerprint runtime(String compiler, boolean ggufParallel) {
    return runtime(compiler, ggufParallel, 8);
  }

  private static RuntimeFingerprint runtime(
      String compiler, boolean ggufParallel, int ggufThreads) {
    return runtime(compiler, ggufParallel, ggufThreads, 256);
  }

  private static RuntimeFingerprint runtime(
      String compiler, boolean ggufParallel, int ggufThreads, int vectorBits) {
    return runtime(compiler, ggufParallel, ggufThreads, vectorBits, "amd64");
  }

  private static RuntimeFingerprint runtime(
      String compiler, boolean ggufParallel, int ggufThreads, int vectorBits, String architecture) {
    return new RuntimeFingerprint(
        "25.0.3",
        "OpenJDK 64-Bit Server VM",
        "Eclipse Adoptium",
        "25.0.3+9",
        compiler,
        "Linux",
        architecture,
        "AMD EPYC-Milan Processor",
        "test-vector",
        true,
        vectorBits,
        vectorBits,
        false,
        false,
        false,
        vectorBits >= 256,
        vectorBits >= 256,
        ggufParallel,
        "persistent",
        ggufThreads,
        2,
        8);
  }

  private static ModelTopology uniformTopology(GgufTensorType type) {
    ModelTopology.LayerTopology layer =
        new ModelTopology.LayerTopology(type, type, type, type, type, type, type);
    return new ModelTopology("llama", 1024, 128, 128, List.of(layer), true);
  }
}
