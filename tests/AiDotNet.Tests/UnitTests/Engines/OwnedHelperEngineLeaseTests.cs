using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using AiDotNet.Audio.Codecs;
using AiDotNet.Audio.Foundations;
using AiDotNet.Audio.Watermarking;
using AiDotNet.Audio.Whisper;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Engines;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SpeechRecognition.Foundation;
using AiDotNet.SpeechRecognition.Robust;
using AiDotNet.TextToSpeech.Vocoders;
using AiDotNet.VisionLanguage.Editing;
using AiDotNet.VisionLanguage.Grounding;
using AiDotNet.VisionLanguage.ThreeD;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Engines;

/// <summary>
/// Helpers that models own must run on the active lease's engine and return to the engine they were built with.
/// The layers inside a helper follow the ambient engine, so any call on the fallback under a lease comes from the helper.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class OwnedHelperEngineLeaseTests
{
    private sealed class CountingEngine : CpuEngine
    {
        private int _calls;
        internal int Calls => Volatile.Read(ref _calls);

        public override Tensor<T> Reshape<T>(Tensor<T> tensor, int[] newShape)
        {
            Interlocked.Increment(ref _calls);
            return base.Reshape(tensor, newShape);
        }

        public override Tensor<T> TensorMatMul<T>(Tensor<T> a, Tensor<T> b)
        {
            Interlocked.Increment(ref _calls);
            return base.TensorMatMul(a, b);
        }

        public override Tensor<T> TensorAdd<T>(Tensor<T> a, Tensor<T> b)
        {
            Interlocked.Increment(ref _calls);
            return base.TensorAdd(a, b);
        }

        public override Tensor<T> TensorMultiply<T>(Tensor<T> a, Tensor<T> b)
        {
            Interlocked.Increment(ref _calls);
            return base.TensorMultiply(a, b);
        }
    }

    private static Tensor<double> Wave(params int[] shape)
    {
        var values = new Tensor<double>(shape);
        for (int i = 0; i < values.Length; i++) values.SetFlat(i, 0.4 * Math.Sin(0.37 * i) + 0.1 * Math.Cos(1.3 * i));
        return values;
    }

    private static readonly LlamaConfiguration TinyLlama = new()
    {
        VocabSize = 8, Hidden = 8, Layers = 1, Heads = 2, KeyValueHeads = 2, Intermediate = 8,
    };

    private static LlamaNetwork<double> Llama(IEngine engine)
    {
        var network = new LlamaNetwork<double>(engine, new List<LayerBase<double>>(), TinyLlama);
        network.InitializeLikeReference(RandomHelper.CreateSeededRandom(3));
        return network;
    }

    // Builds a helper on the given engine and returns a call that runs it.
    private static Func<double[]> Build(string helper, IEngine engine)
    {
        var owned = new List<LayerBase<double>>();
        var random = RandomHelper.CreateSeededRandom(5);
        switch (helper)
        {
            case "HiFiGanDiscriminators":
            {
                // Spectral normalization advances its power iteration on every pass, so two passes would differ on one engine.
                var network = new HiFiGanDiscriminators<double>(engine, new[] { 2, 3 }, 1, widthDivisor: 128, spectralFirstScale: false,
                    initialization: random);
                return () => network.Forward(Wave(256)).SelectMany(r => r.Score.ToArray()).ToArray();
            }
            case "DifferentiableMel":
            {
                var mel = new DifferentiableMel<double>(engine, 4000, 32, 8, 32, 4, 0, 2000);
                return () => mel.Forward(Wave(128)).ToArray();
            }
            case "DifferentiableMelRealFft":
            {
                // Single precision takes the real-FFT path, chosen when the transform is built.
                var mel = new DifferentiableMel<float>(engine, 4000, 32, 8, 32, 4, 0, 2000);
                return () => mel.Forward(Wave(128).Cast<float>()).ToArray().Select(v => (double)v).ToArray();
            }
            case "CenteredComplexStft":
            {
                var stft = new CenteredComplexStft<double>(engine, 16, 4, 16);
                return () => stft.Forward(Wave(64)).Re.ToArray();
            }
            case "InverseStft":
            {
                var istft = new InverseStft<double>(engine, 16, 4, 16);
                return () => istft.Forward(Wave(1, 9, 6), Wave(1, 9, 6)).ToArray();
            }
            case "AntiAliasedSnake":
            {
                var snake = new AntiAliasedSnake<double>(engine, owned, 3);
                return () => snake.Forward(Wave(1, 3, 24)).ToArray();
            }
            case "CodecWaveformGan":
            {
                var gan = new CodecWaveformGan<double>(engine, 4000, new[] { 32 }, new[] { 4 }, Array.Empty<int>(), Array.Empty<double>(),
                    discriminatorChannels: 1, discriminatorWidthDivisor: 1024);
                return () => gan.GeneratorLoss(Wave(128), Wave(2, 64)).ToArray();
            }
            case "XCodec2Decoder":
            {
                var decoder = new XCodec2Decoder<double>(engine,
                    new XCodec2Configuration { DecoderDim = 32, DecoderDepth = 1, DecoderHeads = 2, EncoderRates = new[] { 2, 2 } }, owned);
                return () => decoder.Forward(Wave(5, 32)).ToArray();
            }
            case "PerthWatermarker":
            {
                var watermarker = new PerthWatermarker<double>(engine, hidden: 4);
                return () => watermarker.Apply(Wave(4096).ToArray(), 32000);
            }
            case "LlamaNetwork":
            {
                var network = Llama(engine);
                return () => network.ForwardWithLogits(Wave(1, 4, 8)).Logits.ToArray();
            }
            case "LlamaDecodingState":
            {
                // The network runs on its own engine, so the count is the decoding state's.
                var network = Llama(new CpuEngine());
                var state = new LlamaDecodingState<double>(network, engine, Wave(1, 4, 8), keepHidden: true);
                return () =>
                {
                    state.Restart();
                    state.Advance(new[] { 0, 0 }, new[] { 1, 2 });
                    return state.Logits.SelectMany(row => row).ToArray();
                };
            }
            case "BertNetwork":
            {
                var bert = new BertNetwork<double>(engine, owned, new BertConfiguration
                {
                    VocabSize = 11, Hidden = 8, Layers = 1, Heads = 2, Intermediate = 16, MaxPositions = 16, Dropout = 0,
                });
                return () => bert.Encode(new[,] { { 1, 2, 3 } }).ToArray();
            }
            case "SpiralNetwork":
            {
                var network = new SpiralNetwork<double>(engine, owned, new SpiralConfiguration
                {
                    FirstConvolutions = new[] { (3, 8, 2) }, FirstLayers = 1, FirstHeads = 2, FirstFeedForward = 8,
                    SecondConvolutions = new[] { (3, 8, 2) }, SecondLayers = 1, SecondHeads = 2, SecondFeedForward = 8,
                    PositionalConvKernel = 4, PositionalConvGroups = 2, ProjectionDim = 4, PredictorChannels = 4,
                    ClassifierChannels = 4, VocabSize = 5,
                });
                network.InitializePositionalConvolutions(random);
                // The Transformers alone: the network's own operations already followed the supplied engine.
                return () => Encode(network.First.Transformer, 8).Concat(Encode(network.Second.Transformer, 8)).ToArray();
            }
            case "AvHubertNetwork":
            {
                var network = new AvHubertNetwork<double>(engine, owned, new AvHubertConfiguration
                {
                    EncoderDim = 16, Layers = 1, Heads = 2, FeedForwardDim = 8, FinalDim = 4, Clusters = 5, VocabSize = 5,
                });
                network.Encoder.InitializePositionalConvolution(random);
                return () => Encode(network.Encoder, 16);
            }
            case "VisionTower":
            {
                var tower = new VisionTower<double>(engine, owned, new VisionTowerConfiguration
                {
                    ImageHeight = 8, ImageWidth = 8, PatchSize = 4, Hidden = 8, Layers = 1, Heads = 2, Intermediate = 16,
                });
                tower.InitializeLikeReference(random);
                return () => tower.Forward(Wave(1, 3, 8, 8)).Tokens.ToArray();
            }
            case "WhisperLayerBackend":
            {
                var backend = new WhisperLayerBackend<double>(engine, new WhisperDimensions(4, 3, 4, 1, 1, 8, 8, 4, 1, 1), x => x, (x, _) => x);
                return () => backend.Encode(Wave(4, 6)).ToArray();
            }
            case "BiAttentionFusionBlock":
            {
                var fusion = new BiAttentionFusionBlock<double>(engine, owned, 8, 6, 8, 2);
                return () => fusion.Forward(Wave(1, 4, 8), Wave(1, 3, 6)).Visual.ToArray();
            }
            case "SmartEditQueryTransformer":
            {
                var queries = new SmartEditQueryTransformer<double>(engine, owned, 3, 8, 1, 2, 6, 0.0);
                return () => queries.Forward(Wave(1, 4, 6)).ToArray();
            }
            case "EfficientVitNetwork":
            {
                var network = new EfficientVitNetwork<double>(engine, owned, new EfficientVitConfiguration
                {
                    Widths = new[] { 4, 4, 4, 8, 8 }, Depths = new[] { 1, 1, 1, 1, 1 }, HeadDim = 4,
                }) { Training = false };
                return () => network.Forward(Wave(1, 3, 32, 32)).SelectMany(map => map.ToArray()).ToArray();
            }
            case "CrossScaleFusion":
            {
                var fusion = new CrossScaleFusion<double>(engine, owned, 8, 2);
                foreach (var layer in owned) layer.SetTrainingMode(false);
                return () => fusion.Forward(new[] { Wave(1, 8, 8, 8), Wave(1, 8, 4, 4) }).SelectMany(map => map.ToArray()).ToArray();
            }
            case "PointBertEncoder":
            {
                var encoder = new PointBertEncoder<double>(engine, owned, new PointBertConfiguration
                {
                    Groups = 4, GroupSize = 4, GroupDim = 8, Hidden = 8, Layers = 1, Heads = 2,
                });
                return () => encoder.Forward(Wave(1, 16, 6)).ToArray();
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(helper), helper, "Unknown helper.");
        }

        double[] Encode(PreNormTransformerEncoder<double> encoder, int width) =>
            encoder.Forward(Wave(5, width), training: false, random, 0, 0, 0).ToArray();
    }

    [Theory]
    [InlineData("HiFiGanDiscriminators")]
    [InlineData("DifferentiableMel")]
    [InlineData("DifferentiableMelRealFft")]
    [InlineData("CenteredComplexStft")]
    [InlineData("InverseStft")]
    [InlineData("AntiAliasedSnake")]
    [InlineData("CodecWaveformGan")]
    [InlineData("XCodec2Decoder")]
    [InlineData("PerthWatermarker")]
    [InlineData("LlamaNetwork")]
    [InlineData("LlamaDecodingState")]
    [InlineData("BertNetwork")]
    [InlineData("SpiralNetwork")]
    [InlineData("AvHubertNetwork")]
    [InlineData("VisionTower")]
    [InlineData("WhisperLayerBackend")]
    [InlineData("BiAttentionFusionBlock")]
    [InlineData("SmartEditQueryTransformer")]
    [InlineData("EfficientVitNetwork")]
    [InlineData("CrossScaleFusion")]
    [InlineData("PointBertEncoder")]
    public void HelperFollowsTheLeaseAndReturnsToItsOwnEngine(string helper)
    {
        var supplied = new CountingEngine();
        var construction = new CountingEngine();
        var leased = new CountingEngine();
        Func<double[]> run;
        // Built under one lease, first used under another: neither engine may stay behind.
        using (var lease = ModelEngineLease.Create(construction, ownsEngine: false))
        using (lease.Enter())
            run = Build(helper, supplied);
        int constructionCalls = construction.Calls, suppliedCalls = supplied.Calls;

        double[] underLease;
        using (var lease = ModelEngineLease.Create(leased, ownsEngine: false))
        using (lease.Enter())
            underLease = run();
        Assert.True(leased.Calls > 0, "The leased engine did no work.");
        Assert.Equal(suppliedCalls, supplied.Calls);
        Assert.Equal(constructionCalls, construction.Calls);

        int leasedCalls = leased.Calls;
        var afterLease = run();
        Assert.True(supplied.Calls > suppliedCalls, "The supplied engine did no work after the lease ended.");
        Assert.Equal(leasedCalls, leased.Calls);
        Assert.Equal(constructionCalls, construction.Calls);
        Assert.NotEmpty(underLease);
        Assert.Equal(underLease, afterLease);
    }
}
