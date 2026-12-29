using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Inference;

[Collection(AiDotNet.Tests.TestInfrastructure.DiagnosticsEnvironmentCollection.Name)]
public class InferenceOptimizerTests
{
    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_WhenDiagnosticsEnabled_RecordsDecisions()
    {
        var original = Environment.GetEnvironmentVariable("AIDOTNET_DIAGNOSTICS");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DIAGNOSTICS", "1");
            AiDotNet.Helpers.InferenceDiagnostics.Clear();

            var model = CreateTinyTransformer(taskType: NeuralNetworkTaskType.TextGeneration);
            var config = new InferenceOptimizationConfig
            {
                EnableKVCache = true,
                EnableFlashAttention = false,
                EnablePagedKVCache = false,
                AttentionMasking = AttentionMaskingMode.Auto
            };

            var optimizer = new InferenceOptimizer<float>(config);
            _ = optimizer.OptimizeForInference(model, cloneModel: false);

            var entries = AiDotNet.Helpers.InferenceDiagnostics.Snapshot();
            Assert.Contains(entries, e => e.Area == "InferenceOptimizer" && e.Feature == "KVCachePrecision");
        }
        finally
        {
            AiDotNet.Helpers.InferenceDiagnostics.Clear();
            Environment.SetEnvironmentVariable("AIDOTNET_DIAGNOSTICS", original);
        }
    }

    /// <summary>
    /// Enumerates each top-level layer plus the attention sublayer hosted inside
    /// <see cref="TransformerEncoderBlock{T}"/> composites — the default encoder layout
    /// since LayerHelper emits fused encoder blocks. Mirrors the optimizer's own
    /// block-aware enumeration so these structural assertions track where the
    /// attention layer actually lives.
    /// </summary>
    private static IEnumerable<ILayer<float>> AttentionHosts(NeuralNetworkBase<float> model)
    {
        foreach (var layer in model.Layers)
        {
            yield return layer;
            if (layer is TransformerEncoderBlock<float> block)
                yield return block.AttentionLayer;
        }
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_RewritesMultiHeadAttention_ToFlashAttention_WhenEnabled()
    {
        var model = CreateTinyTransformer(taskType: NeuralNetworkTaskType.Regression);
        Assert.Contains(AttentionHosts(model), l => l is MultiHeadAttentionLayer<float>);

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = false,
            EnableFlashAttention = true,
            AttentionMasking = AttentionMaskingMode.Disabled
        };

        var optimizer = new InferenceOptimizer<float>(config);
        // Clone relies on serialization of every layer in the graph; this test focuses on rewrite behavior.
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: false);

        Assert.True(anyApplied);
        Assert.Contains(AttentionHosts(optimized), l => l is FlashAttentionLayer<float>);
        Assert.DoesNotContain(AttentionHosts(optimized), l => l is MultiHeadAttentionLayer<float>);
    }

    /// <summary>
    /// A loaded model is in evaluation mode and a model that was just trained is not. The attention layers that replace
    /// the originals follow the network, so both answer through the same path.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task InferenceOptimizer_NewAttentionLayers_FollowTheTrainingModeOfTheNetwork(bool training, bool cache)
    {
        await Task.Yield();
        var model = CreateTinyTransformer(taskType: NeuralNetworkTaskType.Regression);
        model.SetTrainingMode(training);

        var optimizer = new InferenceOptimizer<float>(new InferenceOptimizationConfig
        {
            EnableKVCache = cache,
            EnablePagedKVCache = false,
            EnableFlashAttention = !cache,
            AttentionMasking = cache ? AttentionMaskingMode.Causal : AttentionMaskingMode.Disabled
        });
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: false);

        Assert.True(anyApplied);
        Assert.DoesNotContain(AttentionHosts(optimized), l => l is MultiHeadAttentionLayer<float>);
        var mode = typeof(LayerBase<float>).GetField("IsTrainingMode", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(mode);
        Assert.All(AttentionHosts(optimized), l => Assert.Equal(training, mode.GetValue(l)));
    }

    /// <summary>
    /// Under Auto masking the task type says whether a model generates, but a layer built causal stays causal: a
    /// regression transformer whose attention was made causal must not be rewritten into one that attends to future
    /// positions. Disabled still clears the mask.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData(AttentionMaskingMode.Auto, true)]
    [InlineData(AttentionMaskingMode.Disabled, false)]
    public async Task InferenceOptimizer_FlashRewrite_KeepsTheSourceLayersCausalMask_UnderAuto(
        AttentionMaskingMode masking, bool expectCausal)
    {
        await Task.Yield();
        var model = CreateTinyTransformer(taskType: NeuralNetworkTaskType.Regression);
        foreach (var mha in AttentionHosts(model).OfType<MultiHeadAttentionLayer<float>>())
            mha.UseCausalMask = true;

        var optimizer = new InferenceOptimizer<float>(new InferenceOptimizationConfig
        {
            EnableKVCache = false,
            EnableFlashAttention = true,
            AttentionMasking = masking
        });
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: false);

        Assert.True(anyApplied);
        var flash = AttentionHosts(optimized).OfType<FlashAttentionLayer<float>>().ToList();
        Assert.NotEmpty(flash);
        Assert.All(flash, layer => Assert.Equal(expectCausal, layer.Config.UseCausalMask));
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_RewritesMultiHeadAttention_ToCachedAttention_ForTextGeneration_WhenKVCacheEnabled()
    {
        var model = CreateTinyTransformer(taskType: NeuralNetworkTaskType.TextGeneration);
        Assert.Contains(AttentionHosts(model), l => l is MultiHeadAttentionLayer<float>);

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = true,
            EnableFlashAttention = true,
            // Paged KV-cache is industry-standard and enabled by default; keep it enabled for this test.
            AttentionMasking = AttentionMaskingMode.Auto
        };

        var optimizer = new InferenceOptimizer<float>(config);
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: true);

        Assert.True(anyApplied);
        Assert.Contains(AttentionHosts(optimized), l => l is PagedCachedMultiHeadAttention<float>);
        Assert.DoesNotContain(AttentionHosts(optimized), l => l is MultiHeadAttentionLayer<float>);

        foreach (var layer in AttentionHosts(optimized))
        {
            if (layer is PagedCachedMultiHeadAttention<float> cached)
            {
                Assert.True(cached.InferenceMode);
                Assert.NotNull(cached.Kernel);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_RewritesSelfAttention_ToCachedAttention_WhenKVCacheEnabled()
    {
        var model = CreateTinySelfAttentionModel(taskType: NeuralNetworkTaskType.TextGeneration);
        Assert.Contains(model.Layers, l => l is SelfAttentionLayer<float>);

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = true,
            EnablePagedKVCache = false,
            EnableFlashAttention = false,
            AttentionMasking = AttentionMaskingMode.Auto
        };

        var optimizer = new InferenceOptimizer<float>(config);
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: false);

        Assert.True(anyApplied);
        Assert.Contains(optimized.Layers, l => l is CachedMultiHeadAttention<float>);
        Assert.DoesNotContain(optimized.Layers, l => l is SelfAttentionLayer<float>);

        // In-place rewrite expected when cloneModel=false.
        Assert.DoesNotContain(model.Layers, l => l is SelfAttentionLayer<float>);
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_SpeculativeDecoding_UsesNGramDraft_ByDefault()
    {
        var model = CreateTinyTransformer(taskType: NeuralNetworkTaskType.TextGeneration);

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = false,
            EnableFlashAttention = false,
            SpeculativeDecoding = new SpeculativeDecodingOptions { Enabled = true }
        };

        var optimizer = new InferenceOptimizer<float>(config);

        // With no custom draft supplied, speculation defaults to the zero-cost N-gram draft (never throws).
        var (_, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: false);

        Assert.True(anyApplied);
        Assert.NotNull(optimizer.DraftModel);
        Assert.Contains("NGramDraftModel", optimizer.DraftModel.GetType().Name);
        Assert.True(optimizer.DraftModel.VocabSize > 0);
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_SpeculativeDecoding_UsesSuppliedCustomDraft()
    {
        var model = CreateTinyTransformer(taskType: NeuralNetworkTaskType.TextGeneration);

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = false,
            EnableFlashAttention = false,
            SpeculativeDecoding = new SpeculativeDecodingOptions { Enabled = true }
        };

        var optimizer = new InferenceOptimizer<float>(config);
        // A user-supplied draft (as the builder's ConfigureSpeculativeDecoding flows in) takes precedence.
        var customDraft = new AiDotNet.Inference.SpeculativeDecoding.NGramDraftModel<float>(ngramSize: 2, vocabSize: 123);
        optimizer.SetCustomDraftModel(customDraft);

        var (_, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: false);

        Assert.True(anyApplied);
        Assert.NotNull(optimizer.DraftModel);
        Assert.Same(customDraft, optimizer.DraftModel);
        Assert.Equal(123, optimizer.DraftModel.VocabSize);
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_WeightOnlyQuantization_RewritesDenseLayer_OnClonedModel_AndPreservesOutputs()
    {
        var model = CreateTinyDenseModel();

        var input = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 1, 4 });
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = 0.1f * (i + 1);
        }

        var baseline = model.Predict(input);
        var clonedBaseline = model.Clone().Predict(input);
        AssertTensorsClose(baseline, clonedBaseline, 1e-4f, "nested GQA decoder clone");

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = false,
            EnableFlashAttention = false,
            EnableWeightOnlyQuantization = true
        };

        var optimizer = new InferenceOptimizer<float>(config);
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: true);

        Assert.True(anyApplied);
        Assert.Contains(optimized.Layers, l => l.GetType().Name.Contains("QuantizedDenseLayer"));
        Assert.Contains(model.Layers, l => l is DenseLayer<float>);

        var y = optimized.Predict(input);
        Assert.Equal(baseline.Shape.ToArray(), y.Shape.ToArray());

        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(baseline[i] - y[i]) < 1e-1f, $"Mismatch at {i}: {baseline[i]} vs {y[i]}");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_Skips_AttentionLayer_WhenKVCacheEnabled()
    {
        var model = CreateTinyAttentionLayerModel();

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = true,
            EnableFlashAttention = true,
            AttentionMasking = AttentionMaskingMode.Auto
        };

        var optimizer = new InferenceOptimizer<float>(config);
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: true);

        Assert.False(anyApplied);
        Assert.Same(model, optimized);
        Assert.Contains(optimized.Layers, l => l is AttentionLayer<float>);
    }

    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_Skips_GraphAttentionLayer_WhenKVCacheEnabled()
    {
        var model = CreateTinyGraphAttentionModel();

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = true,
            EnableFlashAttention = true,
            AttentionMasking = AttentionMaskingMode.Auto
        };

        var optimizer = new InferenceOptimizer<float>(config);

        // Should not throw: graph attention is not part of inference-time transformer KV-cache rewriting.
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: true);

        Assert.False(anyApplied);
        Assert.Same(model, optimized);
        Assert.Contains(optimized.Layers, l => l is GraphAttentionLayer<float>);
    }

    /// <summary>
    /// A grouped-query decoder (numHeads &gt; numKVHeads) hosts its attention inside a PreLNTransformerBlock,
    /// so enumerate the block's attention sublayer too.
    /// </summary>
    private static IEnumerable<ILayer<float>> PagedAttentionHosts(NeuralNetworkBase<float> model)
    {
        foreach (var layer in model.Layers)
        {
            yield return layer;
            if (layer is PreLNTransformerBlock<float> preLn)
                yield return preLn.AttentionLayer;
        }
    }

    /// <summary>
    /// End-to-end proof that the paged grouped-query attention path is numerically faithful: a tiny GQA decoder
    /// (numHeads=4, numKVHeads=2, RoPE) is optimized with the paged KV cache enabled, and the optimized model's
    /// forward must match the original within fp tolerance. This exercises the whole paged-GQA subsystem — the
    /// kernel's repeat-KV, the layer's narrow K/V projections, the [Q][K][V][O][outBias] weight copy, and (the
    /// key risk) that the paged layer's interleaved RoPE matches the source RotaryPositionalEncodingLayer. A
    /// convention or wiring bug shows up as a large logit divergence here.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_PagedGroupedQueryAttention_MatchesOriginal_AndEnablesPagedCache()
    {
        var model = CreateTinyGqaDecoder();

        // Original hosts a GroupedQueryAttentionLayer nested in a PreLNTransformerBlock.
        Assert.Contains(PagedAttentionHosts(model), l => l is GroupedQueryAttentionLayer<float>);

        var input = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 1, 32 });
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = ((i % 13) - 6) / 6.0f;
        }

        var baseline = model.Predict(input);

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = true,
            EnablePagedKVCache = true,
            EnableFlashAttention = false,
            AttentionMasking = AttentionMaskingMode.Auto
        };

        var optimizer = new InferenceOptimizer<float>(config);
        // cloneModel: true is the serving path (ServableModelWrapper.BuildIncrementalModel clones), which
        // requires PreLNTransformerBlock + its nested GQA to round-trip through serialize/deserialize.
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: true);

        // The GQA was rewritten onto the paged path, and the paged KV cache is live (incremental-generation ready).
        Assert.True(anyApplied);
        Assert.NotNull(optimizer.PagedKVCache);
        Assert.Contains(PagedAttentionHosts(optimized), l => l is PagedCachedMultiHeadAttention<float>);
        Assert.DoesNotContain(PagedAttentionHosts(optimized), l => l is GroupedQueryAttentionLayer<float>);

        var sourceGqa = Assert.IsType<GroupedQueryAttentionLayer<float>>(
            PagedAttentionHosts(model).Single(l => l is GroupedQueryAttentionLayer<float>));
        var pagedGqa = Assert.IsType<PagedCachedMultiHeadAttention<float>>(
            PagedAttentionHosts(optimized).Single(l => l is PagedCachedMultiHeadAttention<float>));
        AssertParameterVectorsEqual(sourceGqa.GetParameters(), pagedGqa.GetParameters(), "paged GQA rewrite");
        AssertParameterVectorsEqual(model.GetParameters(), optimized.GetParameters(), "paged model rewrite");

        var y = optimized.Predict(input);
        Assert.Equal(baseline.Shape.ToArray(), y.Shape.ToArray());
        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(baseline[i] - y[i]) < 1e-3f,
                $"Paged-GQA diverged from the original at {i}: {baseline[i]} vs {y[i]}");
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PagedGroupedQueryAttention_StatelessForward_MatchesSourceLayer(bool useRotaryEncoding)
    {
        const int seqLen = 4;
        const int embDim = 8;
        const int numHeads = 4;
        const int numKVHeads = 2;

        var source = new GroupedQueryAttentionLayer<float>(
            sequenceLength: seqLen,
            embeddingDimension: embDim,
            numHeads: numHeads,
            numKVHeads: numKVHeads,
            activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>(),
            useCausalMask: true);
        var paged = new PagedCachedMultiHeadAttention<float>(
            sequenceLength: seqLen,
            embeddingDimension: embDim,
            headCount: numHeads,
            useCausalMask: true,
            activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>(),
            kvHeadCount: numKVHeads);

        var parameters = source.GetParameters();
        for (int i = 0; i < parameters.Length; i++)
        {
            parameters[i] = ((i % 19) - 9) / 32.0f;
        }
        source.SetParameters(parameters);
        paged.SetParameters(parameters);

        if (useRotaryEncoding)
        {
            source.ConfigurePositionalEncoding(
                PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: seqLen);
            paged.ConfigurePositionalEncoding(
                PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: seqLen);
        }

        var input = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 1, seqLen, embDim });
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = ((i % 13) - 6) / 8.0f;
        }

        AssertParameterVectorsEqual(source.GetParameters(), paged.GetParameters(), "direct paged GQA rewrite");
        AssertTensorsClose(
            source.Forward(input), paged.Forward(input), 1e-3f,
            useRotaryEncoding ? "paged GQA stateless RoPE" : "paged GQA stateless");
    }

    /// <summary>
    /// The non-paged inference path routes the decoder's GQA to CachedGroupedQueryAttention, whose forward now
    /// applies RoPE and grouped-query attention through the device-agnostic engine ops (ApplyRoPEInterleaved +
    /// ScaledDotProductAttentionGqa — dropping managed RoPE + ExpandKVHeads and making the forward GPU-graph
    /// recordable). The optimized model's forward must still match the original managed GQA decoder within fp
    /// tolerance, proving the rewrite onto the recordable ops is numerically faithful.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task InferenceOptimizer_CachedGroupedQueryAttention_RewrittenForward_MatchesOriginal()
    {
        var model = CreateTinyGqaDecoder();
        Assert.Contains(PagedAttentionHosts(model), l => l is GroupedQueryAttentionLayer<float>);

        var input = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 1, 32 });
        for (int i = 0; i < input.Length; i++) input[i] = ((i % 13) - 6) / 6.0f;

        var baseline = model.Predict(input);
        var clonedBaseline = model.Clone().Predict(input);
        AssertTensorsClose(baseline, clonedBaseline, 1e-4f, "nested GQA decoder clone");

        var config = new InferenceOptimizationConfig
        {
            EnableKVCache = true,
            EnablePagedKVCache = false, // non-paged -> CachedGroupedQueryAttention (the rewritten layer)
            EnableFlashAttention = false,
            AttentionMasking = AttentionMaskingMode.Auto
        };

        var optimizer = new InferenceOptimizer<float>(config);
        var (optimized, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: true);

        Assert.True(anyApplied);
        Assert.Contains(PagedAttentionHosts(optimized), l => l is CachedGroupedQueryAttention<float>);
        Assert.DoesNotContain(PagedAttentionHosts(optimized), l => l is GroupedQueryAttentionLayer<float>);

        var sourceGqa = Assert.IsType<GroupedQueryAttentionLayer<float>>(
            PagedAttentionHosts(model).Single(l => l is GroupedQueryAttentionLayer<float>));
        var cachedGqa = Assert.IsType<CachedGroupedQueryAttention<float>>(
            PagedAttentionHosts(optimized).Single(l => l is CachedGroupedQueryAttention<float>));
        AssertParameterVectorsEqual(sourceGqa.GetParameters(), cachedGqa.GetParameters(), "cached GQA rewrite");
        AssertParameterVectorsEqual(model.GetParameters(), optimized.GetParameters(), "cached model rewrite");

        var y = optimized.Predict(input);
        Assert.Equal(baseline.Shape.ToArray(), y.Shape.ToArray());
        for (int i = 0; i < y.Length; i++)
            Assert.True(Math.Abs(baseline[i] - y[i]) < 1e-3f,
                $"Rewritten CachedGQA diverged from the original at {i}: {baseline[i]} vs {y[i]}");
    }

    /// <summary>
    /// Cloning a model goes through serialize → deserialize, so a GroupedQueryAttentionLayer must round-trip
    /// every shape/behaviour argument. This pins the fix for a clone silently dropping RoPE and the causal mask
    /// (they are not restored from metadata) — which diverged the cloned model and, downstream, broke the
    /// incremental-serving clone of a GGUF decoder. A convention/loss bug shows up as a large divergence here.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task GroupedQueryAttention_RoundTripsThroughClone_PreservingRoPEAndCausalMask()
    {
        var model = CreateTinyGqaAttentionModel();

        var input = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 1, 32 });
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = ((i % 11) - 5) / 5.0f;
        }

        var baseline = model.Predict(input);
        var clone = model.Clone();
        var y = clone.Predict(input);

        Assert.Equal(baseline.Shape.ToArray(), y.Shape.ToArray());
        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(baseline[i] - y[i]) < 1e-4f,
                $"Cloned GQA diverged from the original at {i}: {baseline[i]} vs {y[i]}");
        }
    }

    private static NeuralNetworkBase<float> CreateTinyGqaAttentionModel()
    {
        const int seqLen = 4;
        const int embDim = 8;
        const int numHeads = 4;
        const int numKVHeads = 2;
        const int flatSize = seqLen * embDim;

        var gqa = new GroupedQueryAttentionLayer<float>(
            sequenceLength: seqLen,
            embeddingDimension: embDim,
            numHeads: numHeads,
            numKVHeads: numKVHeads,
            activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>(),
            useCausalMask: true);
        gqa.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: seqLen);

        var layers = new List<AiDotNet.Interfaces.ILayer<float>>
        {
            new InputLayer<float>(flatSize),
            new ReshapeLayer<float>(new[] { seqLen, embDim }),
            gqa,
            new FlattenLayer<float>(),
            new DenseLayer<float>(flatSize, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>())
        };

        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.TextGeneration,
            complexity: NetworkComplexity.Simple,
            inputSize: flatSize,
            outputSize: flatSize,
            layers: layers);

        var model = new NeuralNetwork<float>(architecture);

        var p = model.GetParameters();
        var deterministic = new float[p.Length];
        for (int i = 0; i < deterministic.Length; i++)
        {
            deterministic[i] = ((i % 17) - 8) / 16.0f;
        }
        model.UpdateParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<float>(deterministic));

        return model;
    }

    private static void AssertParameterVectorsEqual(
        AiDotNet.Tensors.LinearAlgebra.Vector<float> expected,
        AiDotNet.Tensors.LinearAlgebra.Vector<float> actual,
        string operation)
    {
        Assert.True(expected.Length > 0, $"{operation} source unexpectedly exposed no parameters.");
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-7f,
                $"{operation} changed parameter {i}: {expected[i]} vs {actual[i]}");
        }
    }

    private static void AssertTensorsClose(
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> expected,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> actual,
        float tolerance,
        string operation)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) < tolerance,
                $"{operation} changed output {i}: {expected[i]} vs {actual[i]}");
        }
    }

    private static NeuralNetworkBase<float> CreateTinyGqaDecoder()
    {
        const int seqLen = 4;
        const int embDim = 8;
        const int numHeads = 4;
        const int numKVHeads = 2;
        const int ffnDim = 16;
        const int flatSize = seqLen * embDim;

        var gqa = new GroupedQueryAttentionLayer<float>(
            sequenceLength: seqLen,
            embeddingDimension: embDim,
            numHeads: numHeads,
            numKVHeads: numKVHeads,
            activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>(),
            useCausalMask: true);
        gqa.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: seqLen);

        var layers = new List<AiDotNet.Interfaces.ILayer<float>>
        {
            new InputLayer<float>(flatSize),
            new ReshapeLayer<float>(new[] { seqLen, embDim }),
            new PreLNTransformerBlock<float>(hiddenSize: embDim, ffnDim: ffnDim, attention: gqa, gated: true),
            new FlattenLayer<float>(),
            new DenseLayer<float>(flatSize, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>())
        };

        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.TextGeneration,
            complexity: NetworkComplexity.Simple,
            inputSize: flatSize,
            outputSize: flatSize,
            layers: layers);

        var model = new NeuralNetwork<float>(architecture);

        // Deterministic parameters for a stable, reproducible parity comparison.
        var p = model.GetParameters();
        var deterministic = new float[p.Length];
        for (int i = 0; i < deterministic.Length; i++)
        {
            deterministic[i] = ((i % 17) - 8) / 16.0f;
        }
        model.UpdateParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<float>(deterministic));

        return model;
    }

    private static Transformer<float> CreateTinyTransformer(NeuralNetworkTaskType taskType)
    {
        var architecture = new TransformerArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: taskType,
            numEncoderLayers: 1,
            numDecoderLayers: 0,
            numHeads: 2,
            modelDimension: 8,
            feedForwardDimension: 16,
            complexity: NetworkComplexity.Simple,
            inputSize: 1,
            outputSize: 8,
            dropoutRate: 0.0,
            maxSequenceLength: 4,
            vocabularySize: 0,
            usePositionalEncoding: false);

        return new Transformer<float>(architecture);
    }

    private static NeuralNetworkBase<float> CreateTinySelfAttentionModel(NeuralNetworkTaskType taskType)
    {
        const int seqLen = 4;
        const int embDim = 8;
        const int headCount = 2;
        const int flatSize = seqLen * embDim;

        var layers = new System.Collections.Generic.List<AiDotNet.Interfaces.ILayer<float>>
        {
            new InputLayer<float>(flatSize),
            new ReshapeLayer<float>(new[] { seqLen, embDim }),
            new SelfAttentionLayer<float>(seqLen, embDim, headCount, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>()),
            new FlattenLayer<float>(),
            new DenseLayer<float>(flatSize, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>())
        };

        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: taskType,
            complexity: NetworkComplexity.Simple,
            inputSize: flatSize,
            outputSize: flatSize,
            layers: layers);

        var model = new NeuralNetwork<float>(architecture);

        // Ensure parameters are initialized deterministically for stable tests.
        var p = model.GetParameters();
        var deterministic = new float[p.Length];
        for (int i = 0; i < deterministic.Length; i++)
        {
            deterministic[i] = ((i % 17) - 8) / 8.0f;
        }
        model.UpdateParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<float>(deterministic));

        return model;
    }

    private static NeuralNetworkBase<float> CreateTinyDenseModel()
    {
        const int inSize = 4;
        const int outSize = 3;

        var layers = new System.Collections.Generic.List<AiDotNet.Interfaces.ILayer<float>>
        {
            new InputLayer<float>(inSize),
            new DenseLayer<float>(outSize, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>())
        };

        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: inSize,
            outputSize: outSize,
            layers: layers);

        var model = new NeuralNetwork<float>(architecture);

        var p = model.GetParameters();
        var deterministic = new float[p.Length];
        for (int i = 0; i < deterministic.Length; i++)
        {
            deterministic[i] = ((i % 13) - 6) / 6.0f;
        }
        model.UpdateParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<float>(deterministic));

        return model;
    }

    private static NeuralNetworkBase<float> CreateTinyAttentionLayerModel()
    {
        const int inputSize = 8;
        const int attentionSize = 8;

        var layers = new System.Collections.Generic.List<AiDotNet.Interfaces.ILayer<float>>
        {
            new InputLayer<float>(inputSize),
            new AttentionLayer<float>(attentionSize, activation: (AiDotNet.Interfaces.IActivationFunction<float>?)null),
            new DenseLayer<float>(attentionSize, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>())
        };

        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: inputSize,
            outputSize: attentionSize,
            layers: layers);

        return new NeuralNetwork<float>(architecture);
    }

    private static NeuralNetworkBase<float> CreateTinyGraphAttentionModel()
    {
        const int inputSize = 8;
        const int outputSize = 8;

        var layers = new System.Collections.Generic.List<AiDotNet.Interfaces.ILayer<float>>
        {
            new InputLayer<float>(inputSize),
            new GraphAttentionLayer<float>(inputSize, outputSize, numHeads: 1),
            new DenseLayer<float>(outputSize, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>())
        };

        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: inputSize,
            outputSize: outputSize,
            layers: layers);

        return new NeuralNetwork<float>(architecture);
    }
}
