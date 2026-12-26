using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.PointCloud.Layers;
using AiDotNet.PointCloud.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Which layers the generated CompiledTraining_FollowsTheSecondBatch covers. A layer the generator cannot build is built
/// here or named in <see cref="Unchecked"/>, so a new layer cannot stay unchecked unnoticed.
/// </summary>
public class CompiledReplayInventoryTests
{
    /// <summary>Layers the generator cannot build, built by hand.</summary>
    private static readonly Dictionary<Type, (Func<ILayer<double>> Create, int[] Input)> ByHand = new()
    {
        [typeof(BatchNormalizationLayer<>)] = (() => new BatchNormalizationLayer<double>(), new[] { 6, 5 }),
        [typeof(LayerNormalizationLayer<>)] = (() => new LayerNormalizationLayer<double>(), new[] { 6, 5 }),
        [typeof(RMSNormalizationLayer<>)] = (() => new RMSNormalizationLayer<double>(5), new[] { 6, 5 }),
        [typeof(AiDotNet.NeuralNetworks.Layers.MaxPoolingLayer<>)] = (() => new AiDotNet.NeuralNetworks.Layers.MaxPoolingLayer<double>(2, 2), new[] { 2, 3, 6, 6 }),
        [typeof(AiDotNet.PointCloud.Layers.MaxPoolingLayer<>)] = (() => new AiDotNet.PointCloud.Layers.MaxPoolingLayer<double>(3), new[] { 6, 3 }),
        [typeof(DropoutLayer<>)] = (() => new DropoutLayer<double>(0.5), new[] { 6, 5 }),
        [typeof(GaussianNoiseLayer<>)] = (() => new GaussianNoiseLayer<double>(), new[] { 6, 5 }),
        [typeof(MCDropoutLayer<>)] = (() => new MCDropoutLayer<double>(0.5), new[] { 6, 5 }),
        [typeof(MaskingLayer<>)] = (() => new MaskingLayer<double>(), new[] { 2, 4, 5 }),
        [typeof(EdgeConvLayer<>)] = (() => new EdgeConvLayer<double>(3, 4, 2), new[] { 6, 3 }),
        [typeof(PointConvolutionLayer<>)] = (() => new PointConvolutionLayer<double>(3, 4), new[] { 6, 3 }),
        [typeof(SwiGLUFeedForwardLayer<>)] = (() => new SwiGLUFeedForwardLayer<double>(5), new[] { 2, 4, 5 }),
        [typeof(GeGLUFeedForwardLayer<>)] = (() => new GeGLUFeedForwardLayer<double>(5), new[] { 2, 4, 5 }),
        [typeof(ReGLUFeedForwardLayer<>)] = (() => new ReGLUFeedForwardLayer<double>(5), new[] { 2, 4, 5 }),
        [typeof(BilinearGLUFeedForwardLayer<>)] = (() => new BilinearGLUFeedForwardLayer<double>(5), new[] { 2, 4, 5 }),
        [typeof(PrependCLSTokenLayer<>)] = (() => new PrependCLSTokenLayer<double>(5, seed: 1), new[] { 2, 4, 5 }),
        [typeof(NoisyDenseLayer<>)] = (() => new NoisyDenseLayer<double>(5, 4, seed: 1), new[] { 6, 5 }),
        [typeof(PiecewiseLinearEncodingLayer<>)] = (() => new PiecewiseLinearEncodingLayer<double>(5, 4), new[] { 6, 5 }),
    };

    /// <summary>Layers no test compiles: each needs an inner layer, a cache, several inputs or a parent network.</summary>
    private static readonly string[] Unchecked =
    {
        "ComputerVision.Detection.Backbones.CSPBlock",
        "ComputerVision.Detection.Backbones.CSPBottleneckBlock",
        "Diffusion.Attention.CausalTemporalAttention",
        "Diffusion.Attention.DiffusionAttention",
        "Diffusion.Attention.DiffusionCrossAttention",
        "Diffusion.Attention.FactorizedSpatioTemporalAttention",
        "Diffusion.Attention.Full3DAttention",
        "Diffusion.Attention.MotionModule",
        "Diffusion.Attention.STDiTBlock",
        "Diffusion.Attention.TemporalConvolution",
        "Diffusion.Attention.TemporalSelfAttention",
        "Diffusion.NoisePredictors.DiffusionAttentionLayer",
        "Diffusion.NoisePredictors.DiffusionResBlock",
        "Diffusion.NoisePredictors.TemporalModule3DLayer",
        "Diffusion.NoisePredictors.TemporalResnetBlock3DLayer",
        "Diffusion.NoisePredictors.VideoTransformer3DLayer",
        "Diffusion.StyleTransfer.TLoRAAttentionAdapter",
        "Diffusion.VAE.DownBlock",
        "Diffusion.VAE.UpBlock",
        "Diffusion.VAE.VAEDecoder",
        "Diffusion.VAE.VAEEncoder",
        "Diffusion.VAE.VAEResBlock",
        "DistributedTraining.Layers.TensorParallelAttention",
        "DistributedTraining.Layers.TensorParallelTransformerBlock",
        "Inference.CachedGroupedQueryAttention",
        "Inference.CachedMultiHeadAttention",
        "Inference.PagedCachedMultiHeadAttention",
        "LoRA.Adapters.AdaLoRAAdapter",
        "LoRA.Adapters.ChainLoRAAdapter",
        "LoRA.Adapters.DVoRAAdapter",
        "LoRA.Adapters.DeltaLoRAAdapter",
        "LoRA.Adapters.DenseLoRAAdapter",
        "LoRA.Adapters.DoRAAdapter",
        "LoRA.Adapters.DyLoRAAdapter",
        "LoRA.Adapters.FloraAdapter",
        "LoRA.Adapters.GLoRAAdapter",
        "LoRA.Adapters.GraphConvolutionalLoRAAdapter",
        "LoRA.Adapters.HRAAdapter",
        "LoRA.Adapters.LoHaAdapter",
        "LoRA.Adapters.LoKrAdapter",
        "LoRA.Adapters.LoRADropAdapter",
        "LoRA.Adapters.LoRAFAAdapter",
        "LoRA.Adapters.LoRAPlusAdapter",
        "LoRA.Adapters.LoRAXSAdapter",
        "LoRA.Adapters.LoRETTAAdapter",
        "LoRA.Adapters.LoftQAdapter",
        "LoRA.Adapters.LongLoRAAdapter",
        "LoRA.Adapters.MoRAAdapter",
        "LoRA.Adapters.MultiLoRAAdapter",
        "LoRA.Adapters.NOLAAdapter",
        "LoRA.Adapters.PiSSAAdapter",
        "LoRA.Adapters.QALoRAAdapter",
        "LoRA.Adapters.QLoRAAdapter",
        "LoRA.Adapters.ReLoRAAdapter",
        "LoRA.Adapters.RoSAAdapter",
        "LoRA.Adapters.SLoRAAdapter",
        "LoRA.Adapters.StandardLoRAAdapter",
        "LoRA.Adapters.TiedLoRAAdapter",
        "LoRA.Adapters.VBLoRAAdapter",
        "LoRA.Adapters.VeRAAdapter",
        "LoRA.Adapters.XLoRAAdapter",
        "LoRA.LoRALayer",
        "NeuralNetworks.Layers.AttentiveTransformerLayer",
        "NeuralNetworks.Layers.BatchEnsembleLayer",
        "NeuralNetworks.Layers.ConvSubsamplingLayer",
        "NeuralNetworks.Layers.DuelingCombinationLayer",
        "NeuralNetworks.Layers.FeatureTransformerLayer",
        "NeuralNetworks.Layers.FlashAttentionLayer",
        "NeuralNetworks.Layers.GandalfGFLULayer",
        "NeuralNetworks.Layers.GatedFeatureLearningUnitLayer",
        "NeuralNetworks.Layers.GatedFusionLayer",
        "NeuralNetworks.Layers.LambdaLayer",
        "NeuralNetworks.Layers.NodeEnsembleLayer",
        "NeuralNetworks.Layers.PANNsPoolingLayer",
        "NeuralNetworks.Layers.SSM.HybridBlockScheduler",
        "NeuralNetworks.Layers.SSM.Rwkv7Stack",
        "NeuralNetworks.Layers.TabMEnsembleLayer",
        "NeuralNetworks.Layers.TabNetEncoderLayer",
        "NeuralNetworks.Layers.TemporalFrameSplicingLayer",
        "NeuralNetworks.Layers.TiedEmbeddingHeadLayer",
        "NeuralNetworks.Layers.TokenConditionedDecoderLayer",
        "NeuralNetworks.Layers.UNetConvBlock",
        "NeuralNetworks.Layers.UNetUpBlock",
        "NeuralNetworks.Layers.VGGishAudioEmbedding",
        "NeuralNetworks.Layers.VisionEncoderDecoderLayer",
        "NeuralNetworks.Layers.WhisperConvStemLayer",
        "PhysicsInformed.NeuralOperators.FourierLayer",
        "PointCloud.Layers.TNetLayer",
        "PointCloud.Models.SetAbstractionLayer",
        "UncertaintyQuantification.Layers.BayesianDenseLayer",
    };

    private static string FullName(Type type) => $"{type.Namespace}.{type.Name.Split('`')[0]}".Substring("AiDotNet.".Length);

    public static IEnumerable<object[]> ByHandNames() => ByHand.Keys.Select(t => new object[] { FullName(t) });

    [Theory]
    [MemberData(nameof(ByHandNames))]
    public void HandBuiltLayer_FollowsTheSecondBatch(string name)
    {
        var (create, shape) = ByHand.Single(p => FullName(p.Key) == name).Value;
        Tensor<double> Input(int seed)
        {
            var random = new Random(seed);
            int length = shape.Aggregate(1, (a, b) => a * b);
            return new Tensor<double>(Enumerable.Range(0, length).Select(_ => random.NextDouble() * 2 - 1).ToArray(), shape);
        }

        var layer = create();
        CompiledReplayCheck.FollowsTheSecondBatch(layer, new[] { Input(1) }, new[] { Input(2) }, x => layer.Forward(x[0]));
    }

    [Fact]
    public void EveryLayer_IsCheckedOrNamed()
    {
        static bool Extends(Type type, params Type[] bases)
        {
            for (var b = type.BaseType; b is not null; b = b.BaseType)
                if (b.IsGenericType && bases.Contains(b.GetGenericTypeDefinition())) return true;
            return false;
        }

        var tested = new HashSet<string>(typeof(CompiledReplayInventoryTests).Assembly.GetTypes()
            .Where(t => !t.IsAbstract && Extends(t, typeof(LayerTestBase<>), typeof(GraphLayerTestBase<>),
                typeof(DualInputLayerTestBase<>), typeof(MultiInputLayerTestBase<>)))
            .Select(t => t.Name));
        var missing = typeof(LayerBase<>).Assembly.GetTypes()
            .Where(t => t.IsClass && t.IsPublic && !t.IsAbstract && Extends(t, typeof(LayerBase<>)))
            .Where(t => !ByHand.ContainsKey(t))
            .Where(t => !tested.Contains(t.Name.Split('`')[0] + "Tests"))
            .Select(FullName)
            .OrderBy(n => n, StringComparer.Ordinal).ToArray();

        var added = missing.Except(Unchecked).ToArray();
        var gone = Unchecked.Except(missing).ToArray();
        Assert.True(added.Length == 0 && gone.Length == 0,
            $"Build these layers in ByHand, or name them in Unchecked: {string.Join(", ", added)}. "
            + $"Remove these from Unchecked: {string.Join(", ", gone)}.");
    }
}
