using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using AiDotNet.Tests.Helpers;

namespace AiDotNet.Tests.UnitTests.Training;

/// <summary>
/// The persistence probe samples the head of every trained tensor before and after a step. A streamed weight holds an
/// empty vector until it is paged back, and the probe's Reshape inspected that storage before anything paged it in:
/// OpenVocabSAM, which streams at its default size, threw "View exceeds storage bounds" on its first training step.
/// </summary>
[Collection("FoundationScaleSerial")]
public class FusedTrainingSessionStreamedWeightTests
{
    // The streaming registry is process-wide and single-tenant: a model another test left streaming (an
    // undisposed foundation-scale model) makes auto-detect decline here. This collection runs alone, so
    // starting each test from a clean registry is safe and makes the test independent of run order.
    public FusedTrainingSessionStreamedWeightTests() => NeuralNetworkBase<float>.ResetWeightStreamingForTests();

    [Fact]
    public void TrainingAStreamedModel_ProbesItsPagedOutWeights()
    {
        NeuralNetworkBase<float>.ResetWeightStreamingForTests();
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 32, 32, 3, 0);
        try
        {
            using var model = CreateSmall(architecture);
            // Stream at any size, so this small model takes the path the full-size one takes by default.
            model.ApplyAutoDetectThresholdOverride(1);
            var input = Seeded(42, 1, 3, 32, 32);
            var predicted = model.Predict(input);
            Assert.True(model.WeightStreamingAutoDetected, "the threshold override did not turn streaming on");

            var target = Seeded(7, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, target)));
        }
        finally
        {
            NeuralNetworkBase<float>.ResetWeightStreamingForTests();
        }
    }

    // The first Train can run the probe before any layer boundary has registered the weights with the pool. An
    // unregistered weight still holds its resident vector (RegisterWeight is what empties it), so the probe reads it
    // directly; registering it from a read-only probe would change pool ownership as a side effect.
    [Fact]
    public void TrainingAStreamedModel_WithoutAPrecedingPredict_ProbesItsWeights()
    {
        try
        {
            var input = Seeded(42, 1, 3, 32, 32);
            int[] outputShape;
            using (var shapeProbe = CreateFusedEligible())
                outputShape = shapeProbe.Predict(input).Shape.ToArray();
            NeuralNetworkBase<float>.ResetWeightStreamingForTests();

            // OpenVocabSAM derives its CLIP2SAM boxes from each step's masks, so it trains on the eager tape and never
            // reaches the fused session this test asserts; a static convolutional network does.
            using var model = CreateFusedEligible();
            // A 1 KB resident budget makes every layer boundary evict, and ForceOff keeps training on the fused
            // session (the path that runs the probe) instead of the optimizer-in-backward streaming path.
            model.ConfigureWeightLifetime(new GpuOffloadOptions { StreamingPoolMaxResidentBytes = 1024L });
            model.StreamingTraining = StreamingTrainingMode.ForceOff;
            Assert.True(model.IsWeightStreamingActive, "the weight lifetime configuration did not turn streaming on");
            var target = Seeded(7, outputShape);

            // The counters are process-wide and other collections may train concurrently, so each step is
            // asserted to advance them rather than to land on an exact value. Only the first step pages: it
            // traces the plan through the layer boundaries, while the second replays the compiled plan, which
            // never crosses one. Both run the probe.
            long evictionsBefore = WeightRegistry.GetStreamingReport().EvictionCount;
            for (int step = 1; step <= 2; step++)
            {
                int fusedHitsBefore = TrainingDiagnosticsConfig.FusedOptimizerHits;
                Assert.Null(Record.Exception(() => model.Train(input, target)));
                Assert.True(
                    TrainingDiagnosticsConfig.FusedOptimizerHits > fusedHitsBefore,
                    $"training step {step} did not run on the fused training session");
            }
            Assert.True(
                WeightRegistry.GetStreamingReport().EvictionCount > evictionsBefore,
                "training under a 1 KB resident budget produced no streaming-pool eviction");
        }
        finally
        {
            NeuralNetworkBase<float>.ResetWeightStreamingForTests();
        }
    }

    private static ConvolutionalNeuralNetwork<float> CreateFusedEligible()
        => new(new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple, 0, 32, 32, 3, 10));

    private static OpenVocabSAM<float> CreateSmall(NeuralNetworkArchitecture<float> architecture)
        => new(architecture, new DeterministicTextEncoder<float>(), options: new OpenVocabSAMOptions
        {
            NumClasses = 5,
            ChannelDimensions = [32, 64, 128, 256],
            StageDepths = [1, 1, 1, 1],
            NeckEmbeddingDimension = 64,
            DecoderDimension = 32,
        });

    private static Tensor<float> Seeded(int seed, params int[] shape)
    {
        var tensor = new Tensor<float>(shape);
        var rng = RandomHelper.CreateSeededRandom(seed);
        var span = tensor.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (float)rng.NextDouble();
        return tensor;
    }
}
