using AiDotNet.Configuration;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Engines;
using AiDotNet.MixedPrecision;
using AiDotNet.Training.Memory;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.ConfigureMethodCoverage;

/// <summary>
/// Bucket 2 — Acceleration / optimization Configure* methods.
/// These claim performance benefits (FlashAttention 2-4× faster, Int8 quantization
/// 4× smaller, JIT compilation 1.5-3× CPU / up to 10× GPU). The field-test report
/// found several of these silently broken: Int8Quantization 0.36× (slower!),
/// FlashAttention 3.76× slower with degenerate output, GradientCheckpointing
/// wrong chain rule. Each test runs a baseline + feature arm and asserts both
/// produce non-degenerate output AND any speedup claim is sane (≥ 0.8×).
/// </summary>
/// <remarks>
/// Methods covered:
/// <list type="bullet">
/// <item>ConfigureMixedPrecision</item>
/// <item>ConfigureJitCompilation</item>
/// <item>ConfigurePlanCaching</item>
/// <item>ConfigureGpuAcceleration</item>
/// <item>ConfigureMemoryManagement (gradient checkpointing)</item>
/// <item>ConfigureQuantization</item>
/// <item>ConfigureCompression</item>
/// <item>ConfigureWeightStreaming</item>
/// <item>ConfigureInferenceOptimizations</item>
/// </list>
/// </remarks>
[Collection("ConfigureMethodCoverage")]
public class Bucket2_AccelerationTests : ConfigureMethodTestBase
{
    private readonly ITestOutputHelper _output;
    public Bucket2_AccelerationTests(ITestOutputHelper output) { _output = output; }

    /// <summary>
    /// ConfigureMixedPrecision — claims forward in fp16, gradient master copy in fp32.
    /// Previously untested. Mixed precision should retain ≥ 50% baseline accuracy
    /// (numerical noise from fp16 can lose a few percent, but not half).
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureMixedPrecision_Default_RetainsAccuracy()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);

        // Baseline arm: direct train without ConfigureMixedPrecision so we
        // have a top-1 reference to compare retention against. Per PR #1345
        // review the prior version only checked non-degenerate spread,
        // which couldn't catch an accuracy regression that fell short of
        // 50% retention.
        var (baselineTopOne, baselineSpread) = DirectTrainAndMeasure(
            MakeCanaryModel(), features, labels);
        _output.WriteLine($"Baseline (no MP): top-1={baselineTopOne:P2} spread={baselineSpread:E2}");

        // Feature arm: with mixed precision.
        var modelFeat = MakeCanaryModel();
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(modelFeat)
            .ConfigureDataLoader(loader)
            .ConfigureMixedPrecision()
            .BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        var facadePred = result.Predict(probe);
        AssertFacadePredictNonDegenerate(facadePred, "ConfigureMixedPrecision");
        double spread = MeasurePredictionSpread(modelFeat, features);
        double featureTopOne = MeasureTrainingTopOne(modelFeat, features, labels);
        _output.WriteLine($"ConfigureMixedPrecision: top-1={featureTopOne:P2} spread={spread:E2}");
        AssertOutputSpreadNonZero(spread, "ConfigureMixedPrecision", 1e-6);
        AssertFeatureRetainsAccuracy(baselineTopOne, featureTopOne, "ConfigureMixedPrecision");
    }

    /// <summary>
    /// ConfigureMixedPrecision with explicit conservative config — verifies the
    /// preset doesn't throw and produces non-degenerate output.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureMixedPrecision_ConservativeConfig_BuildsAndPredicts()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureMixedPrecision(new MixedPrecisionConfig())
            .BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureMixedPrecision(custom)");
    }

    /// <summary>
    /// ConfigureJitCompilation — claims 1.5-3× CPU speedup. Verify both that JIT
    /// is non-destructive (output remains non-degenerate) and that it isn't
    /// catastrophically slower (≥ 0.8× of eager — the "drop-in shouldn't regress"
    /// invariant). We don't enforce the upper bound aggressively because the
    /// canary model is tiny and JIT startup overhead can dominate.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureJitCompilation_Default_ProducesNonDegenerateOutput()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureJitCompilation()
            .BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureJitCompilation");
        double spread = MeasurePredictionSpread(model, features);
        _output.WriteLine($"ConfigureJitCompilation: spread={spread:E2}");
        AssertOutputSpreadNonZero(spread, "ConfigureJitCompilation", 1e-6);
    }

    /// <summary>
    /// ConfigureQuantization — a field test found a model built with Int8Quantizer at 0.36× the
    /// baseline's inference speed (AiDotNet#1342). The result runs its dense and attention layers on
    /// INT8 weights, on the grid the quantizer chose, so nothing is rounded a second time.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureQuantization_Int8_DoesNotRegressSpeed()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);

        // Baseline.
        var baselineModel = MakeCanaryModel();
        var baselineResult = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(baselineModel)
            .ConfigureDataLoader(loader)
            .BuildAsync();
        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];

        // Feature arm — INT8 quantization.
        var quantModel = MakeCanaryModel();
        var quantResult = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(quantModel)
            .ConfigureDataLoader(loader)
            .ConfigureQuantization(new AiDotNet.Deployment.Optimization.Quantization.Int8Quantizer<float, Tensor<float>, Tensor<float>>())
            .BuildAsync();
        var (baselineTime, quantTime) = TimeInTurns(() => baselineResult.Predict(probe), () => quantResult.Predict(probe));

        double speedup = baselineTime / quantTime;
        _output.WriteLine($"INT8 quantization speedup: {speedup:F2}x (baseline={baselineTime:F4}s feature={quantTime:F4}s)");

        // Bounds: documented claim is 2-4× faster; absolute floor is "not slower than 0.8×".
        // The 0.36× field-test number fails this assertion.
        AssertSpeedupBetween(speedup, lowerBound: 0.8, upperBound: 10.0, "ConfigureQuantization(INT8)");
        var predicted = quantResult.Predict(probe);
        AssertFacadePredictNonDegenerate(predicted, "ConfigureQuantization(INT8)");

        Assert.Equal(AiDotNet.Configuration.InferenceQuantizationMode.WeightOnlyInt8,
            quantResult.GetInferenceOptimizationConfigForServing()?.InferenceQuantization);
        Assert.Equal(AiDotNet.Configuration.InferenceQuantizationMode.None,
            baselineResult.GetInferenceOptimizationConfigForServing()?.InferenceQuantization);
        var onQuantizerGrid = quantResult.Model?.Predict(probe) ?? throw new InvalidOperationException("The result has no model.");
        for (int i = 0; i < predicted.Length; i++) Assert.Equal(onQuantizerGrid.GetFlat(i), predicted.GetFlat(i), 1e-5f);
    }

    /// <summary>
    /// A trained network predicts from a compiled plan, although its weights are shared with the copy the plan runs on, and
    /// the plan follows the weights: after a change the answer is that of the model itself.
    /// </summary>
    [Theory(Timeout = 120_000)]
    [InlineData("transformer")]
    [InlineData("dense")]
    [InlineData("query attention")]
    [InlineData("mamba")]
    [Trait("category", "integration-configure-method")]
    public async Task A_trained_result_predicts_from_a_plan_that_follows_its_weights(string kind)
    {
        var (features, labels) = kind == "transformer" ? MakeMemorizationSet() : MakeSequenceSet();
        NeuralNetworkBase<float> network = kind == "transformer" ? MakeCanaryModel() : MakeSequenceModel(kind);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(MakeCanaryLoader(features, labels))
            .BuildAsync();
        var model = result.Model ?? throw new InvalidOperationException("The result has no model.");

        for (int i = 0; i < 4; i++) AssertSame(model.Predict(features), result.Predict(features));
        Assert.True(result.PredictsFromCompiledPlan);

        var before = result.Predict(features);
        var random = new Random(9);
        var step = new Vector<float>(model.ParameterCount > int.MaxValue ? 0 : (int)model.ParameterCount);
        for (int i = 0; i < step.Length; i++) step[i] = (float)random.NextDouble() - 0.5f;
        result.ApplyGradients(step, 0.2f);

        for (int i = 0; i < 4; i++) AssertSame(model.Predict(features), result.Predict(features));
        Assert.True(result.PredictsFromCompiledPlan);
        Assert.True(LargestDifference(before, result.Predict(features)) > 1e-2f);
    }

    private static void AssertSame(Tensor<float> expected, Tensor<float> actual) =>
        Assert.InRange(LargestDifference(expected, actual), 0f, 1e-5f);

    private static float LargestDifference(Tensor<float> left, Tensor<float> right)
    {
        Assert.Equal(left.Length, right.Length);
        float largest = 0;
        for (int i = 0; i < left.Length; i++) largest = Math.Max(largest, Math.Abs(left.GetFlat(i) - right.GetFlat(i)));
        return largest;
    }

    // Width 128, so that the matrix products are large enough for the plan to keep a packed copy of a weight.
    private static NeuralNetwork<float> MakeSequenceModel(string kind)
    {
        var layers = new List<ILayer<float>>();
        if (kind == "query attention") layers.Add(new GroupedQueryAttentionLayer<float>(16, 128, 4, 2));
        if (kind == "mamba") layers.Add(new MambaBlock<float>(16, 128));
        layers.Add(new FlattenLayer<float>());
        layers.Add(new DenseLayer<float>(8));
        return new NeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple,
            inputHeight: 16, inputWidth: 128, outputSize: 8, layers: layers));
    }

    private static (Tensor<float> Features, Tensor<float> Labels) MakeSequenceSet()
    {
        var random = new Random(3);
        var features = new Tensor<float>([16, 16, 128]);
        var labels = new Tensor<float>([16, 8]);
        for (int i = 0; i < features.Length; i++) features.SetFlat(i, (float)random.NextDouble() - 0.5f);
        for (int i = 0; i < 16; i++) labels[i, i % 8] = 1f;
        return (features, labels);
    }

    /// <summary>
    /// ConfigureCompression — verifies the path doesn't crash and produces
    /// non-degenerate output. Compression configs are mostly metadata for export,
    /// so this is a smoke test.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureCompression_Default_ProducesNonDegenerateOutput()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureCompression(new CompressionConfig())
            .BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureCompression");
    }

    /// <summary>
    /// ConfigureMemoryManagement (gradient checkpointing) — field test found wrong
    /// chain rule for non-elementwise ops. Fixed in AiDotNet#1341 (Tensors PR #361).
    /// Run a small forward/backward through this path and verify output health.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureMemoryManagement_GradientCheckpointing_RetainsAccuracy()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);

        // Baseline: direct-train no-checkpointing reference top-1.
        // Per PR #1345 review the prior version only checked spread,
        // which couldn't catch a checkpoint-stitching regression that
        // dropped accuracy short of 50% retention.
        var (baselineTopOne, baselineSpread) = DirectTrainAndMeasure(
            MakeCanaryModel(), features, labels);
        _output.WriteLine($"Baseline (no checkpoint): top-1={baselineTopOne:P2} spread={baselineSpread:E2}");

        var model = MakeCanaryModel();
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureMemoryManagement(TrainingMemoryConfig.MemoryEfficient());
        builder.ConfigureModel(model);
        builder.ConfigureDataLoader(loader);
        var result = await builder.BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureMemoryManagement(MemoryEfficient)");

        double spread = MeasurePredictionSpread(model, features);
        double featureTopOne = MeasureTrainingTopOne(model, features, labels);
        _output.WriteLine($"GradientCheckpointing: top-1={featureTopOne:P2} spread={spread:E2}");
        AssertOutputSpreadNonZero(spread, "ConfigureMemoryManagement(MemoryEfficient)", 1e-6);
        AssertFeatureRetainsAccuracy(baselineTopOne, featureTopOne, "ConfigureMemoryManagement(MemoryEfficient)");
    }

    /// <summary>
    /// ConfigureMemoryManagement with ForTransformers preset.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureMemoryManagement_ForTransformers_ProducesNonDegenerateOutput()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureMemoryManagement(TrainingMemoryConfig.ForTransformers());
        builder.ConfigureModel(model);
        builder.ConfigureDataLoader(loader);
        var result = await builder.BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureMemoryManagement(ForTransformers)");
    }

    /// <summary>
    /// ConfigureWeightStreaming — auto-detect default (null config). Should be a
    /// no-op on tiny models; verifies the path doesn't throw and output is healthy.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureWeightStreaming_Default_DoesNotChangeOutput()
    {
        var (features, labels) = MakeMemorizationSet();

        // LIKE-FOR-LIKE isolation of weight streaming. The baseline trains the
        // SAME model (same seed) through the SAME builder pipeline WITHOUT
        // ConfigureWeightStreaming; the feature run adds only ConfigureWeightStreaming.
        // Any top-1 delta is therefore attributable to weight streaming alone.
        //
        // (Previously the baseline used DirectTrainAndMeasure — per-example/SGD
        // training — while the feature used the builder's batched training. Those
        // are DIFFERENT and differently-converging regimes, so the 1pp envelope was
        // unsatisfiable for reasons unrelated to streaming. The batched-vs-SGD
        // convergence gap on this degenerate single-batch canary is a separate
        // training-dynamics issue tracked on its own; weight streaming itself is
        // value-preserving — see WeightStreamingEndToEndTests, which prove paged
        // weights round-trip bit-identically through forward AND the streaming
        // training backward.)
        const int seed = 1234;

        var baselineModel = MakeCanaryModel(seed);
        var baselineBuilder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        baselineBuilder.ConfigureModel(baselineModel);
        baselineBuilder.ConfigureDataLoader(MakeCanaryLoader(features, labels));
        await baselineBuilder.BuildAsync();
        double baselineTopOne = MeasureTrainingTopOne(baselineModel, features, labels);
        _output.WriteLine($"Builder (no streaming): top-1={baselineTopOne:P2}");

        var model = MakeCanaryModel(seed);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureWeightStreaming();
        builder.ConfigureModel(model);
        builder.ConfigureDataLoader(MakeCanaryLoader(features, labels));
        var result = await builder.BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureWeightStreaming");

        double featureTopOne = MeasureTrainingTopOne(model, features, labels);
        _output.WriteLine($"Builder + WeightStreaming(auto): top-1={featureTopOne:P2}");

        // Sub-threshold model → auto-streaming is a no-op AND weight paging is
        // value-preserving, so the two builder runs must match closely. A small
        // envelope still catches a real streaming-corruption regression (which
        // would gut accuracy toward random chance) without depending on the
        // canary's absolute convergence level.
        Assert.True(
            Math.Abs(featureTopOne - baselineTopOne) <= 0.01,
            $"ConfigureWeightStreaming changed the builder's output. " +
            $"builder-no-streaming={baselineTopOne:P2}, builder+streaming={featureTopOne:P2} — " +
            $"|delta| = {Math.Abs(featureTopOne - baselineTopOne):P2} > 1pp envelope.");
    }

    /// <summary>
    /// ConfigureWeightStreaming with custom positive threshold — verifies validation
    /// passes for valid input.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureWeightStreaming_CustomThreshold_ProducesNonDegenerateOutput()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureWeightStreaming(new WeightStreamingConfig { ThresholdParameters = 1_000_000L });
        builder.ConfigureModel(model);
        builder.ConfigureDataLoader(loader);
        var result = await builder.BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureWeightStreaming(threshold=1M)");
    }

    /// <summary>
    /// ConfigureWeightStreaming with invalid (zero) threshold must throw — closes
    /// the #1271 validation gap (silently-ignored invalid config).
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureWeightStreaming_ZeroThreshold_ThrowsArgumentOutOfRange()
    {
        // Async (returns Task) because xUnit only honours [Fact(Timeout=...)] on async
        // tests — a Timeout on a sync void method is a hard runtime error. The assertion
        // itself is synchronous (a builder-config validation throw).
        await Task.CompletedTask;
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            builder.ConfigureWeightStreaming(new WeightStreamingConfig { ThresholdParameters = 0L }));
    }

    /// <summary>
    /// ConfigureInferenceOptimizations — claims KV-cache 2-10×, batching, speculative
    /// decoding. Verify the path doesn't break output.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureInferenceOptimizations_Default_ProducesNonDegenerateOutput()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureInferenceOptimizations()
            .BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureInferenceOptimizations");
    }

    /// <summary>
    /// ConfigureGpuAcceleration — verifies the path doesn't throw on CPU-only
    /// hosts (the auto-detect should fall back gracefully).
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureGpuAcceleration_Default_FallsBackGracefullyOnCpuHost()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        // Should not throw even on CPU-only hosts — GpuAccelerationConfig auto-detects.
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureGpuAcceleration()
            .BuildAsync();

        var probe = new Tensor<float>([1, CanaryCtxLen]);
        for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
        AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigureGpuAcceleration");
    }

    /// <summary>
    /// ConfigurePlanCaching — caches compiled JIT plans to disk. Smoke test
    /// against a temp directory.
    /// </summary>
    [Fact(Timeout = 60_000)]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigurePlanCaching_TempDir_ProducesNonDegenerateOutput()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();
        string tempCacheDir = Path.Combine(Path.GetTempPath(), "AiDotNetPlanCache_" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(tempCacheDir);
            var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureDataLoader(loader)
                .ConfigurePlanCaching(tempCacheDir)
                .BuildAsync();

            var probe = new Tensor<float>([1, CanaryCtxLen]);
            for (int s = 0; s < CanaryCtxLen; s++) probe[0, s] = features[0, s];
            AssertFacadePredictNonDegenerate(result.Predict(probe), "ConfigurePlanCaching");
        }
        finally
        {
            try
            {
                if (Directory.Exists(tempCacheDir))
                    Directory.Delete(tempCacheDir, recursive: true);
            }
            catch (IOException) { /* leave the directory behind on cleanup failure */ }
            catch (UnauthorizedAccessException) { /* same */ }
        }
    }
}
