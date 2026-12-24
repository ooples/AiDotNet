using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// Layers that receive other layers through their constructor (decoder blocks given their attention and, for the
/// mixture-of-experts blocks, their feed-forward layer; encoder-decoder composites given their encoder, decoder and
/// output stacks) must come back from a standalone save: same weights, same settings (the layer's own and every
/// setting of the injected layers), and the same outputs. None of them writes or reads its own metadata: the
/// LayerStateGenerator infers each constructor argument from its same-named field and persists injected layers through
/// LayerStateBag, so these tests pin that generated path. Each test also builds a negative control that differs in one
/// injected setting only, to show the comparison would catch a lost setting.
/// </summary>
public class InjectedSublayerBlockRoundTripTests
{
    private const int Hidden = 8;
    private const int SequenceCapacity = 8;
    private const int Tokens = 4;
    private const double Epsilon = 1e-4;

    /// <summary>
    /// A grouped-query attention with every persisted setting moved off its default: 2 query heads over 1 KV head,
    /// causal, RoPE with a non-default theta and a table longer than the sequence capacity.
    /// </summary>
    private static GroupedQueryAttentionLayer<double> Attention(
        bool causal = true, bool projectionBias = false, double softcap = 0.0, bool outputBias = true)
    {
        var attention = new GroupedQueryAttentionLayer<double>(
            sequenceLength: SequenceCapacity, embeddingDimension: Hidden, numHeads: 2, numKVHeads: 1,
            activationFunction: null, initializationStrategy: null, deferAllocation: false, headDimension: null,
            useProjectionBias: projectionBias, attnLogitSoftcap: softcap, useCausalMask: causal, slidingWindowSize: 0,
            useOutputBias: outputBias);
        attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, ropeTheta: 500000.0, maxSequenceLength: 16);
        return attention;
    }

    private static MoEFeedForwardLayer<double> Moe(int sharedFfnDim = 0) =>
        new MoEFeedForwardLayer<double>(Hidden, 16, numExperts: 3, topK: 2, new GELUActivation<double>(), sharedFfnDim);

    private static Tensor<double> Input()
    {
        var rng = RandomHelper.CreateSeededRandom(2311);
        var input = new Tensor<double>([1, Tokens, Hidden]);
        for (int i = 0; i < input.Length; i++) input[i] = rng.NextDouble() * 2 - 1;
        return input;
    }

    private static double MaxAbsDifference(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Shape.ToArray(), b.Shape.ToArray());
        double worst = 0.0;
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        return worst;
    }

    /// <summary>
    /// Saves <paramref name="block"/> through its metadata and flat parameter vector, rebuilds it through
    /// <see cref="DeserializationHelper.CreateLayerFromType{T}"/>, and checks weights, every persisted setting and the
    /// outputs. Then loads the same weights into <paramref name="control"/>, which differs in one injected setting,
    /// and requires both its metadata and its outputs to differ, so the checks above could have failed.
    /// </summary>
    private static TBlock AssertRoundTrip<TBlock>(TBlock block, TBlock control, Tensor<double>? input = null)
        where TBlock : LayerBase<double>
    {
        var x = input ?? Input();
        block.SetTrainingMode(false);
        var expected = block.Forward(x);
        var weights = block.GetParameters();
        var metadata = block.GetMetadata();

        var restored = Assert.IsType<TBlock>(DeserializationHelper.CreateLayerFromType<double>(
            typeof(TBlock).Name, block.GetInputShape(), block.GetOutputShape(),
            metadata.ToDictionary(pair => pair.Key, pair => (object)pair.Value)));
        restored.SetTrainingMode(false);
        _ = restored.Forward(x);
        restored.SetParameters(weights);

        Assert.Equal(weights.ToArray(), restored.GetParameters().ToArray());
        Assert.Equal(
            metadata.OrderBy(pair => pair.Key, StringComparer.Ordinal).ToList(),
            restored.GetMetadata().OrderBy(pair => pair.Key, StringComparer.Ordinal).ToList());
        Assert.True(MaxAbsDifference(expected, restored.Forward(x)) < 1e-12,
            "The restored block computes a different function from the same weights.");

        control.SetTrainingMode(false);
        _ = control.Forward(x);
        control.SetParameters(weights);
        Assert.NotEqual(
            metadata.OrderBy(pair => pair.Key, StringComparer.Ordinal).ToList(),
            control.GetMetadata().OrderBy(pair => pair.Key, StringComparer.Ordinal).ToList());
        Assert.True(MaxAbsDifference(expected, control.Forward(x)) > 1e-9,
            "The negative control matched, so the output comparison could not detect a lost setting.");

        return restored;
    }

    private static GroupedQueryAttentionLayer<double> RestoredAttention(LayerBase<double> attention)
    {
        var gqa = Assert.IsType<GroupedQueryAttentionLayer<double>>(attention);
        Assert.Equal(2, gqa.NumHeads);
        Assert.Equal(1, gqa.NumKVHeads);
        Assert.Equal(PositionalEncodingType.Rotary, gqa.PositionalEncoding);
        Assert.Equal(500000.0, gqa.RoPETheta);
        return gqa;
    }

    private static void AssertRestoredMoe(MoEFeedForwardLayer<double> moe, int sharedFfnDim)
    {
        Assert.Equal(3, moe.NumExperts);
        Assert.Equal(2, moe.TopK);
        Assert.Equal(sharedFfnDim > 0, moe.HasSharedExpert);
        Assert.IsType<GELUActivation<double>>(moe.ExpertGate(0).ScalarActivation);
    }

    /// <summary>
    /// CohereDecoderBlock round-trips with its injected causal RoPE attention and LayerNorm epsilon. Fails if the
    /// generated factory stops carrying the attention or the epsilon.
    /// </summary>
    [Fact]
    public void CohereDecoderBlock_RoundTrips()
    {
        var restored = AssertRoundTrip(
            new CohereDecoderBlock<double>(Hidden, 16, Attention(), Epsilon),
            new CohereDecoderBlock<double>(Hidden, 16, Attention(causal: false), Epsilon));
        RestoredAttention(restored.AttentionLayer);
        Assert.Equal(Hidden, restored.HiddenSize);
    }

    /// <summary>
    /// StarCoder2DecoderBlock round-trips with an attention that has Q/K/V projection biases. Fails if the
    /// projection-bias setting or any other injected setting is lost.
    /// </summary>
    [Fact]
    public void StarCoder2DecoderBlock_RoundTrips()
    {
        var restored = AssertRoundTrip(
            new StarCoder2DecoderBlock<double>(Hidden, 16, Attention(projectionBias: true), Epsilon),
            new StarCoder2DecoderBlock<double>(Hidden, 16, Attention(causal: false, projectionBias: true), Epsilon));
        Assert.True(RestoredAttention(restored.AttentionLayer).UsesProjectionBias);
    }

    /// <summary>
    /// Gemma2DecoderBlock round-trips with an attention-logit soft-cap and its RMSNorm epsilon. Fails if the soft-cap
    /// or the epsilon is lost.
    /// </summary>
    [Fact]
    public void Gemma2DecoderBlock_RoundTrips()
    {
        var restored = AssertRoundTrip(
            new Gemma2DecoderBlock<double>(Hidden, 16, Attention(softcap: 30.0), Epsilon),
            new Gemma2DecoderBlock<double>(Hidden, 16, Attention(causal: false, softcap: 30.0), Epsilon));
        Assert.Equal(30.0, RestoredAttention(restored.AttentionLayer).AttnLogitSoftcap);
    }

    /// <summary>
    /// DbrxDecoderBlock round-trips with both injected sublayers: the attention and the mixture-of-experts FFN (its
    /// expert count, top-k and gate activation). Fails if either injected layer, or the MoE gate activation (which
    /// fell back to SiLU while nothing stored it), is lost.
    /// </summary>
    [Fact]
    public void DbrxDecoderBlock_RoundTrips()
    {
        var restored = AssertRoundTrip(
            new DbrxDecoderBlock<double>(Hidden, Attention(), Moe(), Epsilon),
            new DbrxDecoderBlock<double>(Hidden, Attention(causal: false), Moe(), Epsilon));
        RestoredAttention(restored.AttentionLayer);
        AssertRestoredMoe(restored.Moe, sharedFfnDim: 0);
    }

    /// <summary>
    /// MoEDecoderBlock round-trips with a mixture-of-experts FFN that has a shared expert (the Qwen2-MoE layout).
    /// Fails if the shared-expert width is lost, which would also change the parameter count.
    /// </summary>
    [Fact]
    public void MoEDecoderBlock_RoundTrips()
    {
        var restored = AssertRoundTrip(
            new MoEDecoderBlock<double>(Hidden, Attention(), Moe(sharedFfnDim: 12), Epsilon),
            new MoEDecoderBlock<double>(Hidden, Attention(causal: false), Moe(sharedFfnDim: 12), Epsilon));
        RestoredAttention(restored.AttentionLayer);
        AssertRestoredMoe(restored.Moe, sharedFfnDim: 12);
    }

    /// <summary>
    /// PreLNTransformerBlock, the one block that persists its attention by hand (its "Attn." keys are kept so existing
    /// saves still load), round-trips with the same checks.
    /// </summary>
    [Fact]
    public void PreLNTransformerBlock_RoundTrips()
    {
        var restored = AssertRoundTrip(
            new PreLNTransformerBlock<double>(Hidden, 16, Attention(), new SiLUActivation<double>(), gated: true),
            new PreLNTransformerBlock<double>(Hidden, 16, Attention(causal: false), new SiLUActivation<double>(), gated: true));
        RestoredAttention(restored.AttentionLayer);
    }

    /// <summary>
    /// A checkpoint's RMSNorm epsilon (Llama 2, Mistral and TinyLlama use 1e-5) survives a save. The control differs
    /// only in the epsilon, so the check fails if a restored block falls back to the 1e-6 default.
    /// </summary>
    [Fact]
    public void PreLNTransformerBlock_RoundTripsItsNormEpsilon()
    {
        var restored = AssertRoundTrip(
            new PreLNTransformerBlock<double>(Hidden, 16, Attention(), new SiLUActivation<double>(), gated: true, normEpsilon: 0.05),
            new PreLNTransformerBlock<double>(Hidden, 16, Attention(), new SiLUActivation<double>(), gated: true));
        Assert.Equal(0.05, Convert.ToDouble(restored.Norm1.GetEpsilon()));
        Assert.Equal(0.05, Convert.ToDouble(restored.Norm2.GetEpsilon()));
    }

    /// <summary>
    /// A bias-free block (no FFN biases, no attention output bias) has exactly the LLaMA-style parameter count and
    /// round-trips without the biases coming back. The control differs only in the attention output bias, which it
    /// has: initialized to zero it computes the same function, so the control's metadata differs and its own forward
    /// with a nonzero bias is checked separately.
    /// </summary>
    [Fact]
    public void PreLNTransformerBlock_BiasFree_HasNoBiasParametersAndRoundTrips()
    {
        var block = new PreLNTransformerBlock<double>(
            Hidden, 16, Attention(outputBias: false), new SiLUActivation<double>(), gated: true, ffnBiasMode: BiasMode.Never);
        block.SetTrainingMode(false);
        _ = block.Forward(Input());
        // Q (8x8) + K, V (8x4 each: one KV head of width 4) + O (8x8) + gate, up (8x16) + down (16x8) + two norms (8).
        int expected = 64 + 32 + 32 + 64 + 3 * 128 + 2 * Hidden;
        Assert.Equal(expected, block.ParameterCount);

        var withBias = new PreLNTransformerBlock<double>(
            Hidden, 16, Attention(), new SiLUActivation<double>(), gated: true);
        withBias.SetTrainingMode(false);
        _ = withBias.Forward(Input());
        // The default keeps today's biases: attention output (8) and FFN gate, up (16 each) and down (8).
        Assert.Equal(expected + Hidden + 16 + 16 + Hidden, withBias.ParameterCount);

        var metadata = block.GetMetadata();
        var restored = Assert.IsType<PreLNTransformerBlock<double>>(DeserializationHelper.CreateLayerFromType<double>(
            typeof(PreLNTransformerBlock<double>).Name, block.GetInputShape(), block.GetOutputShape(),
            metadata.ToDictionary(pair => pair.Key, pair => (object)pair.Value)));
        restored.SetTrainingMode(false);
        _ = restored.Forward(Input());
        Assert.Equal(expected, restored.ParameterCount);
        restored.SetParameters(block.GetParameters());
        Assert.True(MaxAbsDifference(block.Forward(Input()), restored.Forward(Input())) < 1e-12);
    }

    /// <summary>
    /// A block saved before the bias options existed (no "FfnBiasMode" or "Attn.UseOutputBias" key) loads with the
    /// biases it was saved with.
    /// </summary>
    [Fact]
    public void PreLNTransformerBlock_OldMetadata_LoadsWithBiases()
    {
        var block = new PreLNTransformerBlock<double>(Hidden, 16, Attention(), new SiLUActivation<double>(), gated: true);
        block.SetTrainingMode(false);
        _ = block.Forward(Input());
        // A legacy payload has neither the handwritten PascalCase keys nor the generated camelCase ones, and no generated
        // attention construction blob (which would let the generated factory restore the new configuration).
        var metadata = block.GetMetadata()
            .Where(pair => !IsPostBiasOptionKey(pair.Key))
            .ToDictionary(pair => pair.Key, pair => (object)pair.Value);
        Assert.DoesNotContain(metadata.Keys, IsPostBiasOptionKey);
        Assert.Contains("Attn.LayerType", metadata.Keys);

        var restored = Assert.IsType<PreLNTransformerBlock<double>>(DeserializationHelper.CreateLayerFromType<double>(
            typeof(PreLNTransformerBlock<double>).Name, block.GetInputShape(), block.GetOutputShape(), metadata));
        restored.SetTrainingMode(false);
        _ = restored.Forward(Input());
        Assert.Equal(block.ParameterCount, restored.ParameterCount);
        var weights = block.GetParameters();
        for (int i = 0; i < weights.Length; i++) weights[i] += 0.01 * (i % 7);   // nonzero biases too
        block.SetParameters(weights);
        restored.SetParameters(weights);
        Assert.True(MaxAbsDifference(block.Forward(Input()), restored.Forward(Input())) < 1e-12);
    }

    // Keys a block written before the bias options existed could not have had: either casing of the two bias options
    // (handwritten "FfnBiasMode"/"Attn.UseOutputBias", generated "ffnBiasMode"/"Attn.useOutputBias") and the generated
    // construction blob of the attention sublayer.
    private static bool IsPostBiasOptionKey(string key)
        => string.Equals(key, "FfnBiasMode", StringComparison.OrdinalIgnoreCase)
           || string.Equals(key, "Attn.UseOutputBias", StringComparison.OrdinalIgnoreCase)
           || string.Equals(key, "attention", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// A grouped-query attention payload saved before the output-bias option existed still carries its activation and
    /// every other constructor key. The generated factory must not pick the constructor that needs the missing key on the
    /// strength of the activation alone; the legacy path rebuilds it with the bias that layer always had.
    /// </summary>
    [Fact]
    public void GroupedQueryAttention_MetadataWithoutOutputBiasKey_RebuildsWithBias()
    {
        var attention = Attention();
        attention.SetTrainingMode(false);
        _ = attention.Forward(Input());
        var metadata = attention.GetMetadata()
            .Where(pair => !string.Equals(pair.Key, "useOutputBias", StringComparison.OrdinalIgnoreCase))
            .ToDictionary(pair => pair.Key, pair => (object)pair.Value);
        Assert.Contains(metadata.Keys, key => key.StartsWith("__aidotnet_scalar_activation_", StringComparison.Ordinal));

        var restored = Assert.IsType<GroupedQueryAttentionLayer<double>>(DeserializationHelper.CreateLayerFromType<double>(
            typeof(GroupedQueryAttentionLayer<double>).Name, attention.GetInputShape(), attention.GetOutputShape(), metadata));
        restored.SetTrainingMode(false);
        _ = restored.Forward(Input());
        Assert.True(restored.UsesOutputBias);
        Assert.Equal(attention.ParameterCount, restored.ParameterCount);
        var weights = attention.GetParameters();
        for (int i = 0; i < weights.Length; i++) weights[i] += 0.01 * (i % 5);
        attention.SetParameters(weights);
        restored.SetParameters(weights);
        Assert.True(MaxAbsDifference(attention.Forward(Input()), restored.Forward(Input())) < 1e-12);
    }

    /// <summary>
    /// The attention output bias is a real parameter when on (a nonzero bias shifts every output) and absent when off.
    /// </summary>
    [Fact]
    public void GroupedQueryAttention_OutputBias_IsOptional()
    {
        var with = Attention();
        var without = Attention(outputBias: false);
        with.SetTrainingMode(false);
        without.SetTrainingMode(false);
        var x = Input();
        _ = with.Forward(x);
        _ = without.Forward(x);
        Assert.Equal(with.ParameterCount - Hidden, without.ParameterCount);

        // Same weights, output bias zero: the same function.
        var weights = with.GetParameters();
        var shared = new Vector<double>((int)without.ParameterCount);
        for (int i = 0; i < shared.Length; i++) shared[i] = weights[i];
        without.SetParameters(shared);
        for (int i = shared.Length; i < weights.Length; i++) weights[i] = 0.0;
        with.SetParameters(weights);
        Assert.True(MaxAbsDifference(with.Forward(x), without.Forward(x)) < 1e-12);

        // A nonzero output bias moves the output by exactly the bias.
        for (int i = shared.Length; i < weights.Length; i++) weights[i] = 0.5;
        with.SetParameters(weights);
        var shiftedOut = with.Forward(x);
        var plainOut = without.Forward(x);
        for (int i = 0; i < plainOut.Length; i++) Assert.Equal(plainOut[i] + 0.5, shiftedOut[i], 10);
    }

    /// <summary>
    /// The feed-forward activation a checkpoint's <c>hidden_act</c> names survives a save for the Cohere and
    /// StarCoder2 blocks. Each control keeps the block's old fixed activation.
    /// </summary>
    [Fact]
    public void CohereAndStarCoder2Blocks_RoundTripTheirFeedForwardActivation()
    {
        AssertRoundTrip(
            new CohereDecoderBlock<double>(Hidden, 16, Attention(), Epsilon, new ExactGELUActivation<double>()),
            new CohereDecoderBlock<double>(Hidden, 16, Attention(), Epsilon));
        AssertRoundTrip(
            new StarCoder2DecoderBlock<double>(Hidden, 16, Attention(), Epsilon, new ExactGELUActivation<double>()),
            new StarCoder2DecoderBlock<double>(Hidden, 16, Attention(), Epsilon));
    }

    /// <summary>
    /// Gemma-2's <c>query_pre_attn_scalar</c> survives a save. The control scales scores by 1/sqrt(head dim).
    /// </summary>
    [Fact]
    public void Gemma2DecoderBlock_RoundTripsTheQueryPreAttentionScalar()
    {
        var attention = Attention(softcap: 30.0);
        attention.ConfigureQueryPreAttentionScalar(9.0);
        var restored = AssertRoundTrip(
            new Gemma2DecoderBlock<double>(Hidden, 16, attention, Epsilon),
            new Gemma2DecoderBlock<double>(Hidden, 16, Attention(softcap: 30.0), Epsilon));
        Assert.Equal(1.0 / 3.0, RestoredAttention(restored.AttentionLayer).AttentionScale, 12);
    }

    /// <summary>
    /// A block whose metadata has lost its injected attention is refused rather than rebuilt without it: no
    /// constructor can be called without the layer, so the rebuild must fail loudly.
    /// </summary>
    [Fact]
    public void MissingInjectedAttention_IsRejected()
    {
        var block = new CohereDecoderBlock<double>(Hidden, 16, Attention(), Epsilon);
        var full = block.GetMetadata();
        Assert.Contains(full, pair => pair.Value.StartsWith("aidotnet-layer-v1:", StringComparison.Ordinal));
        var metadata = full
            .Where(pair => !pair.Value.StartsWith("aidotnet-layer-v1:", StringComparison.Ordinal))
            .ToDictionary(pair => pair.Key, pair => (object)pair.Value);

        Assert.ThrowsAny<Exception>(() => DeserializationHelper.CreateLayerFromType<double>(
            typeof(CohereDecoderBlock<double>).Name, block.GetInputShape(), block.GetOutputShape(), metadata));
    }

    private static Tensor<double> TokenIds(int vocabulary, int length)
    {
        var ids = new Tensor<double>([1, length]);
        for (int i = 0; i < length; i++) ids[i] = (i * 7 + 3) % vocabulary;
        return ids;
    }

    private static Tensor<double> Features(int length, int width)
    {
        var rng = RandomHelper.CreateSeededRandom(4127);
        var features = new Tensor<double>([1, length, width]);
        for (int i = 0; i < features.Length; i++) features[i] = rng.NextDouble() * 2 - 1;
        return features;
    }

    /// <summary>
    /// TokenConditionedDecoderLayer (MusicGen/AudioGen) round-trips with its injected encoder stack, decoder embedding,
    /// decoder stack and output head. The control differs only in the output head's activation.
    /// </summary>
    [Fact]
    public void TokenConditionedDecoderLayer_RoundTrips()
    {
        TokenConditionedDecoderLayer<double> Build(IActivationFunction<double> head) => new(
            encoderLayers: [new EmbeddingLayer<double>(31, Hidden), new DenseLayer<double>(Hidden)],
            decoderEmbedding: new EmbeddingLayer<double>(17, Hidden),
            decoderLayers: [new DenseLayer<double>(Hidden), new LayerNormalizationLayer<double>()],
            outputLayer: new DenseLayer<double>(17, head),
            encoderVocabularySize: 31,
            decoderVocabularySize: 17,
            maximumDecoderLength: 6);

        var restored = AssertRoundTrip(
            Build(new IdentityActivation<double>()), Build(new ReLUActivation<double>()), TokenIds(31, 5));
        Assert.Collection(restored.GetSubLayers(),
            layer => Assert.IsType<EmbeddingLayer<double>>(layer),
            layer => Assert.IsType<DenseLayer<double>>(layer),
            layer => Assert.IsType<EmbeddingLayer<double>>(layer),
            layer => Assert.IsType<DenseLayer<double>>(layer),
            layer => Assert.IsType<LayerNormalizationLayer<double>>(layer),
            layer => Assert.IsType<DenseLayer<double>>(layer));
    }

    /// <summary>
    /// VisionEncoderDecoderLayer (Donut, Pix2Struct) round-trips with its injected stacks. The control differs only in
    /// the output head's activation.
    /// </summary>
    [Fact]
    public void VisionEncoderDecoderLayer_RoundTrips()
    {
        VisionEncoderDecoderLayer<double> Build(IActivationFunction<double> head) => new(
            encoderLayers: [new DenseLayer<double>(Hidden), new LayerNormalizationLayer<double>()],
            decoderEmbedding: new EmbeddingLayer<double>(17, Hidden),
            decoderLayers: [new DenseLayer<double>(Hidden)],
            outputLayer: new DenseLayer<double>(17, head),
            decoderVocabularySize: 17,
            maximumDecoderLength: 6);

        var restored = AssertRoundTrip(
            Build(new IdentityActivation<double>()), Build(new ReLUActivation<double>()), Features(4, 6));
        Assert.Collection(restored.GetSubLayers(),
            layer => Assert.IsType<DenseLayer<double>>(layer),
            layer => Assert.IsType<LayerNormalizationLayer<double>>(layer),
            layer => Assert.IsType<EmbeddingLayer<double>>(layer),
            layer => Assert.IsType<DenseLayer<double>>(layer),
            layer => Assert.IsType<DenseLayer<double>>(layer));
    }
}
