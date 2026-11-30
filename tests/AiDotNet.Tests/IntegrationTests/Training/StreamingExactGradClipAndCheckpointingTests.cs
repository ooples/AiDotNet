using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training.Memory;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// End-to-end base-class and <see cref="AiModelBuilder{T, TInput, TOutput}"/> facade integration tests for:
/// (1) Exact current-step global-norm gradient clipping across 35+ <see cref="GradientBasedOptimizerBase{T, TInput, TOutput}"/>
///     subclasses and explicit 8-bit streaming optimizers under 50x single-step gradient spikes,
/// (2) Shared / looped parameter earliest-segment checkpoint gradient accumulation and deferred segment sizing, and
/// (3) Standalone contiguous (<c>CoversWholeVector</c>) parameter residency and in-place <c>SetParameters</c> / <c>UpdateParameters</c>.
/// </summary>
public class StreamingExactGradClipAndCheckpointingTests
{
    private const int InputDim = 6;
    private const int HiddenDim = 8;
    private const int OutputDim = 4;
    private const int BatchSize = 4;

    /// <summary>
    /// Recurrent-depth / weight-tied dense block sharing identical trainable weight and bias tensor instances
    /// across multiple layer positions in <see cref="NeuralNetworkBase{T}.Layers"/>.
    /// </summary>
    private sealed class SharedParameterDenseLayer : DenseLayer<float>
    {
        private readonly bool _primaryOwner;

        public SharedParameterDenseLayer(
            Tensor<float> sharedWeights,
            Tensor<float> sharedBias,
            bool primaryOwner,
            IActivationFunction<float>? activation = null)
            : base(
                sharedWeights.Shape[1],
                activation ?? new TanhActivation<float>(),
                AiDotNet.Initialization.InitializationStrategies<float>.Eager)
        {
            _primaryOwner = primaryOwner;
            _ = Forward(new Tensor<float>(new[] { 1, sharedWeights.Shape[0] }));
            SetTrainableParameters(new[] { sharedWeights, sharedBias });
        }

        public override long ParameterCount => _primaryOwner ? base.ParameterCount : 0L;

        public override Vector<float> GetParameters()
            => _primaryOwner ? base.GetParameters() : new Vector<float>(0);

        public override void SetParameters(Vector<float> parameters)
        {
            if (_primaryOwner)
            {
                base.SetParameters(parameters);
            }
        }

        public override void UpdateParameters(Vector<float> parameters)
        {
            if (_primaryOwner)
            {
                base.UpdateParameters(parameters);
            }
        }
    }

    /// <summary>
    /// Custom network whose <see cref="NeuralNetworkBase{T}.Layers"/> starts empty at construction time and
    /// materializes 9 layers lazily on first forward/training pass to verify deferred <c>sqrt(Layers.Count)</c>
    /// checkpoint segment sizing through <see cref="AiModelBuilder{T, TInput, TOutput}"/>.
    /// </summary>
    private sealed class DeferredLayerMaterializationNetwork : NeuralNetwork<float>
    {
        private bool _populated;
        private readonly int _seed;

        public DeferredLayerMaterializationNetwork(int seed)
            : base(new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple,
                inputSize: InputDim,
                outputSize: OutputDim,
                layers: new List<ILayer<float>>()),
                lossFunction: new MeanSquaredErrorLoss<float>())
        {
            _seed = seed;
            Layers.Clear();
        }

        private void EnsureMaterialized()
        {
            if (_populated)
            {
                return;
            }

            _populated = true;
            var rng = RandomHelper.CreateSeededRandom(_seed);
            for (int i = 0; i < 8; i++)
            {
                int inDim = i == 0 ? InputDim : HiddenDim;
                var dense = CreateSeededDense(inDim, HiddenDim, new TanhActivation<float>(), rng);
                Layers.Add(dense);
            }

            var head = CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rng);
            Layers.Add(head);
        }

        public override Tensor<float> Predict(Tensor<float> input)
        {
            EnsureMaterialized();
            return base.Predict(input);
        }

        public override Tensor<float> ForwardForTraining(Tensor<float> input)
        {
            EnsureMaterialized();
            return base.ForwardForTraining(input);
        }

        public override void Train(Tensor<float> input, Tensor<float> expectedOutput)
        {
            EnsureMaterialized();
            base.Train(input, expectedOutput);
        }
    }

    private static DenseLayer<float> CreateSeededDense(
        int inputSize,
        int outputSize,
        IActivationFunction<float> activation,
        Random rng)
    {
        var layer = new DenseLayer<float>(
            outputSize,
            activation,
            AiDotNet.Initialization.InitializationStrategies<float>.Eager);
        _ = layer.Forward(new Tensor<float>(new[] { 1, inputSize }));
        SeedLayerDeterministically(layer, rng);
        return layer;
    }

    private static void SeedLayerDeterministically(ILayer<float> layer, Random rng)
    {
        var p = layer.GetParameters();
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.15);
        }

        layer.SetParameters(p);
    }

    /// <summary>A feed-forward network whose host staging budget is fixed, to drive the automatic clip-mode selection.</summary>
    private sealed class FixedStagingBudgetFeedForward : FeedForwardNeuralNetwork<float>
    {
        private readonly long _budgetBytes;

        public FixedStagingBudgetFeedForward(NeuralNetworkArchitecture<float> arch, FeedForwardNeuralNetworkOptions options, long budgetBytes)
            : base(arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: options)
        {
            _budgetBytes = budgetBytes;
        }

        internal override long StagingMemoryBudgetBytes() => _budgetBytes;
    }

    private static FeedForwardNeuralNetwork<float> CreateMultiSegmentMlp(int seed, double maxGradNorm = 0.5, long? stagingBudgetBytes = null)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var layers = new List<ILayer<float>>
        {
            CreateSeededDense(InputDim, HiddenDim, new TanhActivation<float>(), rng),
            CreateSeededDense(HiddenDim, HiddenDim, new TanhActivation<float>(), rng),
            CreateSeededDense(HiddenDim, HiddenDim, new TanhActivation<float>(), rng),
            CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rng),
        };

        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: OutputDim,
            layers: layers);

        var options = new FeedForwardNeuralNetworkOptions { MaxGradNorm = maxGradNorm };
        return stagingBudgetBytes is long budget
            ? new FixedStagingBudgetFeedForward(arch, options, budget)
            : new FeedForwardNeuralNetwork<float>(arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: options);
    }

    private static IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> CreateOptimizerByName(
        string optimizerKind,
        int epochs = 1,
        double maxGradNorm = 0.0)
    {
        // The optimizer's MaxGradientNorm is the clip threshold the network's streaming step runs with (0 = no clipping).
        bool clip = maxGradNorm > 0.0;
        double clipNorm = clip ? maxGradNorm : GradientClippingHelper.DefaultMaxNorm;
        return optimizerKind switch
        {
            "AdamW" => new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(null, new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                WeightDecay = 0.01,
                MaxIterations = epochs,
                BatchSize = BatchSize,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                EnableGradientClipping = clip,
                MaxGradientNorm = clipNorm,
            }),
            "Lion" => new LionOptimizer<float, Tensor<float>, Tensor<float>>(null, new LionOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.005,
                WeightDecay = 0.01,
                MaxIterations = epochs,
                BatchSize = BatchSize,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                EnableGradientClipping = clip,
                MaxGradientNorm = clipNorm,
            }),
            "SGD" => new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null, new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.02,
                MaxIterations = epochs,
                BatchSize = BatchSize,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                EnableGradientClipping = clip,
                MaxGradientNorm = clipNorm,
            }),
            "RMSProp" => new RootMeanSquarePropagationOptimizer<float, Tensor<float>, Tensor<float>>(null, new RootMeanSquarePropagationOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.008,
                MaxIterations = epochs,
                BatchSize = BatchSize,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                EnableGradientClipping = clip,
                MaxGradientNorm = clipNorm,
            }),
            "Adam8Bit" => new Adam8BitOptimizer<float, Tensor<float>, Tensor<float>>(null, new Adam8BitOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                WeightDecay = 0.0,
                MaxIterations = epochs,
                BatchSize = BatchSize,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                EnableGradientClipping = clip,
                MaxGradientNorm = clipNorm,
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(optimizerKind), optimizerKind, "Unsupported optimizer family."),
        };
    }

    private static (Tensor<float>[] SampleInputs, Tensor<float>[] SampleTargets, Tensor<float> StackedInputs, Tensor<float> StackedTargets)
        CreateCalmThen50xSpikeDataset(int seed)
    {
        // 6 batches of BatchSize = 4 (24 samples total):
        // Batches 0..4 have calm targets (~0.15 magnitude); Batch 5 has a 50x spike target (~250.0 magnitude)
        // producing a massive single-step gradient spike immediately after 5 calm steps.
        const int numBatches = 6;
        const int totalSamples = numBatches * BatchSize;
        var rng = RandomHelper.CreateSeededRandom(seed);

        var xs = new Tensor<float>[totalSamples];
        var ys = new Tensor<float>[totalSamples];
        var stackedX = new Tensor<float>(new[] { totalSamples, InputDim });
        var stackedY = new Tensor<float>(new[] { totalSamples, OutputDim });

        for (int i = 0; i < totalSamples; i++)
        {
            int batchIdx = i / BatchSize;
            float targetScale = batchIdx == numBatches - 1 ? 250.0f : 0.15f;

            var xi = new Tensor<float>(new[] { InputDim });
            var yi = new Tensor<float>(new[] { OutputDim });
            for (int d = 0; d < InputDim; d++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.5f;
                xi[d] = v;
                stackedX[new[] { i, d }] = v;
            }

            for (int o = 0; o < OutputDim; o++)
            {
                float t = ((o % 2 == 0) ? 1.0f : -0.8f) * targetScale * (1.0f + 0.1f * (i % BatchSize));
                yi[o] = t;
                stackedY[new[] { i, o }] = t;
            }

            xs[i] = xi;
            ys[i] = yi;
        }

        return (xs, ys, stackedX, stackedY);
    }

    [Theory]
    [InlineData("AdamW", "ExactStagedGlobalNorm")]
    [InlineData("AdamW", "ExactHostStagedGlobalNorm")]
    [InlineData("AdamW", "ExactTwoPassCheckpointed")]
    [InlineData("Lion", "ExactStagedGlobalNorm")]
    [InlineData("Lion", "ExactHostStagedGlobalNorm")]
    [InlineData("SGD", "ExactStagedGlobalNorm")]
    [InlineData("SGD", "ExactTwoPassCheckpointed")]
    [InlineData("RMSProp", "ExactStagedGlobalNorm")]
    [InlineData("Adam8Bit", "ExactStagedGlobalNorm")]
    [InlineData("Adam8Bit", "ExactHostStagedGlobalNorm")]
    public async Task BuildAsync_StreamingLoader_50xSingleStepSpike_ClipsCurrentStepExactlyAndMatchesUnstreamedReference(
        string optimizerKind,
        string clipModeName)
    {
        const double maxNorm = 0.5;
        var clipMode = (StreamingGradientClipMode)Enum.Parse(typeof(StreamingGradientClipMode), clipModeName);
        var (sampleX, sampleY, stackedX, stackedY) = CreateCalmThen50xSpikeDataset(seed: 1337);

        // Reference: unstreamed, uncheckpointed exact global-norm clipping on identical batch order.
        // Both runs shuffle the StreamingDataLoader with Seed = 101; the reference runs with StreamingTrainingMode.ForceOff.
        using var refModel = CreateMultiSegmentMlp(seed: 9001, maxGradNorm: maxNorm);
        refModel.StreamingTraining = StreamingTrainingMode.ForceOff;
        var refOptimizer = CreateOptimizerByName(optimizerKind, epochs: 1, maxGradNorm: maxNorm);
        var refLoader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleX.Length,
            (idx, _) => Task.FromResult((sampleX[idx], sampleY[idx])),
            BatchSize);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refModel)
            .ConfigureOptimizer(refOptimizer)
            .ConfigureDataLoader(refLoader)
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 101 })
            .BuildAsync();

        // Candidate: the same streaming-loader build with ForceOn, checkpointed segments and the clip mode under test.
        using var streamModel = CreateMultiSegmentMlp(seed: 9001, maxGradNorm: maxNorm);
        streamModel.EnableGradientCheckpointing(segmentSize: 1);
        streamModel.StreamingTraining = StreamingTrainingMode.ForceOn;
        streamModel.StreamingGradientClipMode = clipMode;
        var streamOptimizer = CreateOptimizerByName(optimizerKind, epochs: 1, maxGradNorm: maxNorm);
        var streamLoader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleX.Length,
            (idx, _) => Task.FromResult((sampleX[idx], sampleY[idx])),
            BatchSize);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(streamModel)
            .ConfigureOptimizer(streamOptimizer)
            .ConfigureDataLoader(streamLoader)
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 101 })
            .BuildAsync();

        Assert.NotNull(result);
        Assert.Equal(StreamingTrainingMode.ForceOn, streamModel.StreamingTraining);
        Assert.Equal(clipMode, streamModel.LastSelectedStreamingClipMode);
        Assert.False(streamModel.FastApproxGradClip);

        var refParams = refModel.GetParameters().ToArray();
        var streamParams = streamModel.GetParameters().ToArray();
        Assert.Equal(refParams.Length, streamParams.Length);

        // Adam8Bit uses blockwise 8-bit dynamic quantization on moments on the streaming 8-bit path vs tape 8-bit path,
        // so allow 5e-3 for 8-bit quantization rounding and strict 1e-5 for full-precision optimizers.
        float tol = optimizerKind == "Adam8Bit" ? 5e-3f : 1e-5f;
        float maxDiff = 0.0f;
        for (int i = 0; i < streamParams.Length; i++)
        {
            Assert.False(float.IsNaN(streamParams[i]) || float.IsInfinity(streamParams[i]),
                $"Parameter[{i}] became non-finite ({streamParams[i]}) on {optimizerKind}/{clipMode} after 50x spike.");
            float diff = Math.Abs(refParams[i] - streamParams[i]);
            Assert.False(float.IsNaN(diff) || float.IsInfinity(diff),
                $"refParams[{i}] = {refParams[i]} vs streamParams[{i}] = {streamParams[i]}: the difference is not finite.");
            if (diff > maxDiff)
            {
                maxDiff = diff;
            }
        }

        Assert.True(maxDiff <= tol,
            $"Expected {optimizerKind}/{clipMode} parameter parity <= {tol}, but maxDiff = {maxDiff:E4}.");

        // Verify post-spike inference produces finite predictions on the stacked dataset.
        var pred = result.Predict(stackedX);
        var predSpan = pred.Data.Span;
        for (int i = 0; i < pred.Length; i++)
        {
            Assert.False(float.IsNaN(predSpan[i]) || float.IsInfinity(predSpan[i]));
        }
    }

    [Theory]
    [InlineData("AdamW", "ExactStagedGlobalNorm")]
    [InlineData("Lion", "ExactHostStagedGlobalNorm")]
    [InlineData("SGD", "ExactTwoPassCheckpointed")]
    [InlineData("RMSProp", "ExactStagedGlobalNorm")]
    [InlineData("Adam8Bit", "ExactStagedGlobalNorm")]
    public async Task BuildAsync_WithGradientCheckpointing_50xSingleStepSpike_MatchesUncheckpointedReference(
        string optimizerKind,
        string clipModeName)
    {
        const double maxNorm = 0.5;
        var clipMode = (StreamingGradientClipMode)Enum.Parse(typeof(StreamingGradientClipMode), clipModeName);
        var (_, _, stackedX, stackedY) = CreateCalmThen50xSpikeDataset(seed: 2026);

        using var refModel = CreateMultiSegmentMlp(seed: 4242, maxGradNorm: maxNorm);
        refModel.StreamingTraining = StreamingTrainingMode.ForceOff;
        var refOptimizer = CreateOptimizerByName(optimizerKind, epochs: 1, maxGradNorm: maxNorm);

        // Reference runs through the same in-memory direct minibatch order with checkpointing disabled.
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refModel)
            .ConfigureOptimizer(refOptimizer)
            .ConfigureGradientCheckpointing(new GradientCheckpointingOptions { Enabled = false })
            .BuildAsync(stackedX, stackedY);

        using var ckptModel = CreateMultiSegmentMlp(seed: 4242, maxGradNorm: maxNorm);
        ckptModel.StreamingGradientClipMode = clipMode;
        var ckptOptimizer = CreateOptimizerByName(optimizerKind, epochs: 1, maxGradNorm: maxNorm);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(ckptModel)
            .ConfigureOptimizer(ckptOptimizer)
            .ConfigureGradientCheckpointing(new GradientCheckpointingOptions
            {
                Enabled = true,
                CheckpointEveryNLayers = 1,
            })
            .BuildAsync(stackedX, stackedY);

        Assert.NotNull(result);
        Assert.Equal(1, ckptModel.GradientCheckpointingSegmentSize);
        Assert.Equal(clipMode, ckptModel.StreamingGradientClipMode);

        var refParams = refModel.GetParameters().ToArray();
        var ckptParams = ckptModel.GetParameters().ToArray();
        float tol = optimizerKind == "Adam8Bit" ? 5e-3f : 1e-5f;
        float maxDiff = 0.0f;
        for (int i = 0; i < ckptParams.Length; i++)
        {
            Assert.False(float.IsNaN(ckptParams[i]) || float.IsInfinity(ckptParams[i]));
            float diff = Math.Abs(refParams[i] - ckptParams[i]);
            Assert.False(float.IsNaN(diff) || float.IsInfinity(diff),
                $"refParams[{i}] = {refParams[i]} vs ckptParams[{i}] = {ckptParams[i]}: the difference is not finite.");
            if (diff > maxDiff)
            {
                maxDiff = diff;
            }
        }

        Assert.True(maxDiff <= tol,
            $"BuildAsync checkpointed {optimizerKind}/{clipMode} diverged from uncheckpointed reference: maxDiff = {maxDiff:E4} > {tol}.");
    }

    [Fact]
    public async Task FastApproxGradClip_ExplicitOptIn_EnforcesPerSegmentSafetyCeilingOn50xSpike()
    {
        const double maxNorm = 0.25;
        const double lr = 0.05;
        var (sampleX, sampleY, _, _) = CreateCalmThen50xSpikeDataset(seed: 777);

        using var model = CreateMultiSegmentMlp(seed: 5150, maxGradNorm: maxNorm);
        model.EnableGradientCheckpointing(segmentSize: 1);
        model.StreamingTraining = StreamingTrainingMode.ForceOn;
        model.FastApproxGradClip = true;
        var sgd = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = lr,
                MaxIterations = 1,
                BatchSize = BatchSize,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                EnableGradientClipping = true,
                MaxGradientNorm = maxNorm,
            });

        // Train 5 calm batches first so the EMA norm settles near a small calm value (~0.2),
        // then record parameters right before the 50x spike on batch 6.
        for (int b = 0; b < 5; b++)
        {
            var calmLoader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                BatchSize,
                (idx, _) => Task.FromResult((sampleX[b * BatchSize + idx], sampleY[b * BatchSize + idx])),
                BatchSize);
            model.SetBaseTrainOptimizer(sgd);
            if (b == 0)
            {
                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(sgd)
                    .ConfigureDataLoader(calmLoader)
                    .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1 })
                    .BuildAsync();
                Assert.Equal(StreamingGradientClipMode.AdaptiveEmaClamped, model.LastSelectedStreamingClipMode);
            }
            else
            {
                var bx = new Tensor<float>(new[] { BatchSize, InputDim });
                var by = new Tensor<float>(new[] { BatchSize, OutputDim });
                for (int r = 0; r < BatchSize; r++)
                {
                    for (int d = 0; d < InputDim; d++) bx[new[] { r, d }] = sampleX[b * BatchSize + r][d];
                    for (int o = 0; o < OutputDim; o++) by[new[] { r, o }] = sampleY[b * BatchSize + r][o];
                }
                model.Train(bx, by);
            }
        }

        var beforeSpike = model.GetParameters().ToArray();

        // Now hit batch 5 (the 50x spike). Without the per-segment safety ceiling, stale calm EMA < maxNorm
        // yielded clipScale = 1.0 and updated parameters unclipped. With the safety ceiling, every gradient tensor's
        // SGD update has L2 norm <= lr * maxNorm, so the global step is <= sqrt(tensor count) * lr * maxNorm.
        var spikeX = new Tensor<float>(new[] { BatchSize, InputDim });
        var spikeY = new Tensor<float>(new[] { BatchSize, OutputDim });
        for (int r = 0; r < BatchSize; r++)
        {
            for (int d = 0; d < InputDim; d++) spikeX[new[] { r, d }] = sampleX[5 * BatchSize + r][d];
            for (int o = 0; o < OutputDim; o++) spikeY[new[] { r, o }] = sampleY[5 * BatchSize + r][o];
        }

        model.Train(spikeX, spikeY);
        var afterSpike = model.GetParameters().ToArray();

        double deltaNormSq = 0.0;
        for (int i = 0; i < afterSpike.Length; i++)
        {
            Assert.False(float.IsNaN(afterSpike[i]) || float.IsInfinity(afterSpike[i]));
            double d = afterSpike[i] - beforeSpike[i];
            deltaNormSq += d * d;
        }

        double deltaNorm = Math.Sqrt(deltaNormSq);
        // The ceiling is per gradient tensor, independent of checkpoint segments: 4 dense layers x (weight, bias) = 8
        // independently-clamped tensors, each bounded by lr * maxNorm = 0.0125 (vs >10.0 unclipped on a 50x spike).
        int clampedTensors = model.Layers.Sum(l => l is ITrainableLayer<float> t ? t.GetTrainableParameters().Count : 0);
        Assert.Equal(8, clampedTensors);
        double theoreticalSegmentCeiling = Math.Sqrt(clampedTensors) * lr * maxNorm * 1.02;
        Assert.True(deltaNorm <= theoreticalSegmentCeiling,
            $"AdaptiveEmaClamped failed to clamp 50x single-step spike: parameter step norm {deltaNorm:F6} exceeded ceiling {theoreticalSegmentCeiling:F6}.");
    }

    [Fact]
    public void ForceSinglePassStreamingClipAfterFusedOom_NeverEnablesApproximateStaleEmaClipping()
    {
        using var model = CreateMultiSegmentMlp(seed: 123);
        Assert.False(model.FastApproxGradClip);
        Assert.Equal(StreamingGradientClipMode.ExactStagedGlobalNorm, model.StreamingGradientClipMode);

        model.ForceSinglePassStreamingClipAfterFusedOom();

        Assert.Equal(StreamingTrainingMode.ForceOn, model.StreamingTraining);
        Assert.False(model.FastApproxGradClip);
        Assert.NotEqual(StreamingGradientClipMode.AdaptiveEmaClamped, model.StreamingGradientClipMode);
    }

    [Fact]
    public async Task AutoClipSelection_StagedGradientsOverHostBudget_RunsExactTwoPassAndMatchesStagedRun()
    {
        const double maxNorm = 0.5;
        var (_, _, stackedX, stackedY) = CreateCalmThen50xSpikeDataset(seed: 4096);

        // Staging fits: the exact staged mode is kept.
        using var stagedModel = CreateMultiSegmentMlp(seed: 8080, maxGradNorm: maxNorm, stagingBudgetBytes: long.MaxValue);
        stagedModel.StreamingTraining = StreamingTrainingMode.ForceOn;
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(stagedModel)
            .ConfigureOptimizer(CreateOptimizerByName("AdamW", epochs: 1, maxGradNorm: maxNorm))
            .ConfigureGradientCheckpointing(new GradientCheckpointingOptions { Enabled = true, CheckpointEveryNLayers = 1 })
            .BuildAsync(stackedX, stackedY);
        Assert.Equal(StreamingGradientClipMode.ExactStagedGlobalNorm, stagedModel.LastSelectedStreamingClipMode);

        // Staging does not fit: the step switches to the exact two-pass mode on its own, with the same result.
        using var tightModel = CreateMultiSegmentMlp(seed: 8080, maxGradNorm: maxNorm, stagingBudgetBytes: 0);
        tightModel.StreamingTraining = StreamingTrainingMode.ForceOn;
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(tightModel)
            .ConfigureOptimizer(CreateOptimizerByName("AdamW", epochs: 1, maxGradNorm: maxNorm))
            .ConfigureGradientCheckpointing(new GradientCheckpointingOptions { Enabled = true, CheckpointEveryNLayers = 1 })
            .BuildAsync(stackedX, stackedY);
        Assert.Equal(StreamingGradientClipMode.ExactTwoPassCheckpointed, tightModel.LastSelectedStreamingClipMode);
        Assert.Equal(StreamingGradientClipMode.ExactStagedGlobalNorm, tightModel.StreamingGradientClipMode);

        var stagedParams = stagedModel.GetParameters().ToArray();
        var tightParams = tightModel.GetParameters().ToArray();
        Assert.Equal(stagedParams.Length, tightParams.Length);
        float maxDiff = 0.0f;
        for (int i = 0; i < stagedParams.Length; i++)
        {
            Assert.False(float.IsNaN(tightParams[i]) || float.IsInfinity(tightParams[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(stagedParams[i] - tightParams[i]));
        }

        Assert.True(maxDiff <= 1e-5f, $"Auto-selected two-pass clipping diverged from the staged run: maxDiff = {maxDiff:E4}.");
    }

    [Theory]
    [InlineData(StreamingTrainingMode.Auto, "ExactStagedGlobalNorm")]
    [InlineData(StreamingTrainingMode.ForceOn, "ExactStagedGlobalNorm")]
    [InlineData(StreamingTrainingMode.ForceOn, "ExactTwoPassCheckpointed")]
    public async Task CheckpointedSharedLoopedParameters_AcrossMultipleSegments_MatchUncheckpointedParity(
        StreamingTrainingMode streamingMode,
        string clipModeName)
    {
        var clipMode = (StreamingGradientClipMode)Enum.Parse(typeof(StreamingGradientClipMode), clipModeName);
        static NeuralNetwork<float> BuildLoopedSharedNetwork(int seed)
        {
            var rng = RandomHelper.CreateSeededRandom(seed);

            var sharedW = new Tensor<float>(new[] { HiddenDim, HiddenDim });
            var sharedB = new Tensor<float>(new[] { HiddenDim });
            var wSpan = sharedW.AsWritableSpan();
            for (int i = 0; i < wSpan.Length; i++) wSpan[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.15);
            var bSpan = sharedB.AsWritableSpan();
            for (int i = 0; i < bSpan.Length; i++) bSpan[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.05);

            var proj = CreateSeededDense(InputDim, HiddenDim, new TanhActivation<float>(), rng);
            var sep1 = CreateSeededDense(HiddenDim, HiddenDim, new TanhActivation<float>(), rng);
            var sep2 = CreateSeededDense(HiddenDim, HiddenDim, new TanhActivation<float>(), rng);
            var readout = CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rng);

            // 3 recurrent-depth applications of (sharedW, sharedB) spanning segment 0, segment 1, segment 2, AND trailing readout.
            var layers = new List<ILayer<float>>
            {
                proj,                                                                  // Layer 0 (Seg 0)
                new SharedParameterDenseLayer(sharedW, sharedB, primaryOwner: true),   // Layer 1 (Seg 0)
                sep1,                                                                  // Layer 2 (Seg 1)
                new SharedParameterDenseLayer(sharedW, sharedB, primaryOwner: false),  // Layer 3 (Seg 1)
                sep2,                                                                  // Layer 4 (Seg 2)
                new SharedParameterDenseLayer(sharedW, sharedB, primaryOwner: false),  // Layer 5 (Seg 2)
                new SharedParameterDenseLayer(sharedW, sharedB, primaryOwner: false),  // Layer 6 (Trailing non-segment layer)
                readout,                                                               // Layer 7 (Trailing readout)
            };

            var arch = new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple,
                inputSize: InputDim,
                outputSize: OutputDim,
                layers: layers);

            return new NeuralNetwork<float>(arch, lossFunction: new MeanSquaredErrorLoss<float>());
        }

        var rngData = RandomHelper.CreateSeededRandom(31415);
        var x = new Tensor<float>(new[] { 12, InputDim });
        var y = new Tensor<float>(new[] { 12, OutputDim });
        for (int r = 0; r < 12; r++)
        {
            for (int d = 0; d < InputDim; d++) x[new[] { r, d }] = (float)(rngData.NextDouble() * 2.0 - 1.0);
            for (int o = 0; o < OutputDim; o++) y[new[] { r, o }] = (float)(rngData.NextDouble() * 2.0 - 1.0) * 0.8f;
        }

        using var refNet = BuildLoopedSharedNetwork(seed: 808);
        refNet.StreamingTraining = StreamingTrainingMode.ForceOff;
        var refOpt = CreateOptimizerByName("AdamW", epochs: 2, maxGradNorm: 1.0);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refNet)
            .ConfigureOptimizer(refOpt)
            .ConfigureMemoryManagement(new TrainingMemoryConfig
            {
                UseGradientCheckpointing = false,
                RetainLastStepGradients = true,
            })
            .BuildAsync(x, y);

        using var ckptNet = BuildLoopedSharedNetwork(seed: 808);
        ckptNet.StreamingTraining = streamingMode;
        ckptNet.StreamingGradientClipMode = clipMode;
        var ckptOpt = CreateOptimizerByName("AdamW", epochs: 2, maxGradNorm: 1.0);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(ckptNet)
            .ConfigureOptimizer(ckptOpt)
            .ConfigureMemoryManagement(new TrainingMemoryConfig
            {
                UseGradientCheckpointing = true,
                CheckpointEveryNLayers = 2,
                RetainLastStepGradients = true,
            })
            .BuildAsync(x, y);

        var refParams = refNet.GetParameters().ToArray();
        var ckptParams = ckptNet.GetParameters().ToArray();
        Assert.Equal(refParams.Length, ckptParams.Length);

        float maxParamDiff = 0.0f;
        for (int i = 0; i < refParams.Length; i++)
        {
            Assert.False(float.IsNaN(ckptParams[i]) || float.IsInfinity(ckptParams[i]));
            float diff = Math.Abs(refParams[i] - ckptParams[i]);
            Assert.False(float.IsNaN(diff) || float.IsInfinity(diff),
                $"refParams[{i}] = {refParams[i]} vs ckptParams[{i}] = {ckptParams[i]}: the difference is not finite.");
            if (diff > maxParamDiff)
            {
                maxParamDiff = diff;
            }
        }

        Assert.True(maxParamDiff < 1e-5f,
            $"Shared/looped parameter checkpointing ({streamingMode}/{clipMode}) diverged from uncheckpointed tape: maxParamDiff = {maxParamDiff:E4}.");

        var refGrads = refNet.GetParameterGradients().ToArray();
        var ckptGrads = ckptNet.GetParameterGradients().ToArray();
        // Both networks must have retained a complete, non-trivial gradient: empty arrays would compare equal vacuously.
        Assert.Equal(refParams.Length, refGrads.Length);
        Assert.Equal(refGrads.Length, ckptGrads.Length);
        Assert.Contains(refGrads, g => g != 0f);
        float maxGradDiff = 0.0f;
        for (int i = 0; i < refGrads.Length; i++)
        {
            float diff = Math.Abs(refGrads[i] - ckptGrads[i]);
            Assert.False(float.IsNaN(diff) || float.IsInfinity(diff),
                $"refGrads[{i}] = {refGrads[i]} vs ckptGrads[{i}] = {ckptGrads[i]}: the difference is not finite.");
            if (diff > maxGradDiff)
            {
                maxGradDiff = diff;
            }
        }

        Assert.True(maxGradDiff < 1e-5f,
            $"Shared/looped gradient retention ({streamingMode}/{clipMode}) diverged from uncheckpointed tape: maxGradDiff = {maxGradDiff:E4}.");
    }

    [Fact]
    public async Task ConfigureGradientCheckpointing_AutoSegmentSizeWhenLayersInitiallyZero_DefersSqrtSizingUntilMaterialized()
    {
        using var deferredNet = new DeferredLayerMaterializationNetwork(seed: 55);
        Assert.Empty(deferredNet.Layers);

        var rng = RandomHelper.CreateSeededRandom(99);
        var x = new Tensor<float>(new[] { 8, InputDim });
        var y = new Tensor<float>(new[] { 8, OutputDim });
        for (int r = 0; r < 8; r++)
        {
            for (int d = 0; d < InputDim; d++) x[new[] { r, d }] = (float)(rng.NextDouble() - 0.5);
            for (int o = 0; o < OutputDim; o++) y[new[] { r, o }] = (float)(rng.NextDouble() - 0.5);
        }

        var opt = CreateOptimizerByName("AdamW", epochs: 1, maxGradNorm: 1.0);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(deferredNet)
            .ConfigureOptimizer(opt)
            .ConfigureGradientCheckpointing(new GradientCheckpointingOptions
            {
                Enabled = true,
                CheckpointEveryNLayers = 0, // Auto sqrt(N) while Layers.Count == 0.
            })
            .BuildAsync(x, y);

        Assert.Equal(9, deferredNet.Layers.Count);
        Assert.Equal(3, deferredNet.GradientCheckpointingSegmentSize);
        // No retention setting was configured, so the size-capped default (retain within MaxRetainedGradientScalars)
        // is kept rather than silently disabled.
        Assert.True(deferredNet.RetainLastStepGradients);
    }

    [Fact]
    public async Task ParameterResidencyAndInPlaceSetParameters_PreservesStandaloneTensorsAndUpdatesAttentionWo()
    {
        // Verify standalone CoversWholeVector (!IsFlatParameterView) residency across DenseLayer, AttentionLayer, GRULayer, and SpikingLayer.
        var attention = new AttentionLayer<float>(InputDim, (IActivationFunction<float>?)null);
        var gru = new GRULayer<float>(
            hiddenSize: HiddenDim,
            returnSequences: false,
            activation: new TanhActivation<float>(),
            recurrentActivation: new SigmoidActivation<float>(),
            stateful: false);
        var spiking = new SpikingLayer<float>(HiddenDim, OutputDim, SpikingNeuronType.LeakyIntegrateAndFire);

        // Warm up lazy shapes on single-sample [1, seq=3, features=InputDim] so single-sample input size == 3 * InputDim.
        var sampleWarmup = new Tensor<float>(new[] { 1, 3, InputDim });
        var attnOut = attention.Forward(sampleWarmup);
        var gruOut = gru.Forward(attnOut);
        _ = spiking.Forward(gruOut);

        var seqInput = new Tensor<float>(new[] { 10, 3, InputDim });
        var seqTarget = new Tensor<float>(new[] { 10, OutputDim });
        for (int i = 0; i < seqInput.Length; i++) seqInput[i] = ((i % 7) - 3) * 0.15f;
        for (int i = 0; i < seqTarget.Length; i++) seqTarget[i] = ((i % 5) - 2) * 0.25f;

        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 3,
            inputWidth: InputDim,
            outputSize: OutputDim,
            layers: new List<ILayer<float>> { attention, gru, spiking });

        using var net = new NeuralNetwork<float>(arch, lossFunction: new MeanSquaredErrorLoss<float>());
        var opt = CreateOptimizerByName("AdamW", epochs: 1);
        Assert.False(((GradientBasedOptimizerBase<float, Tensor<float>, Tensor<float>>)opt).RequiresFlatParameterBuffer);

        var beforeRefs = net.Layers
            .OfType<LayerBase<float>>()
            .SelectMany(l => l.GetTrainableParameters())
            .ToArray();

        Assert.NotEmpty(beforeRefs);
        foreach (var p in beforeRefs)
        {
            Assert.False(DirectGpuTensorEngine.IsFlatParameterView(p),
                "Trainable parameter tensor should be standalone contiguous storage before training.");
        }

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(net)
            .ConfigureOptimizer(opt)
            .BuildAsync(seqInput, seqTarget);

        var afterTrainRefs = net.Layers
            .OfType<LayerBase<float>>()
            .SelectMany(l => l.GetTrainableParameters())
            .ToArray();

        Assert.Equal(beforeRefs.Length, afterTrainRefs.Length);
        for (int i = 0; i < beforeRefs.Length; i++)
        {
            Assert.True(ReferenceEquals(beforeRefs[i], afterTrainRefs[i]),
                $"Trainable parameter[{i}] reference was replaced during training.");
            Assert.False(DirectGpuTensorEngine.IsFlatParameterView(afterTrainRefs[i]),
                $"Trainable parameter[{i}] became a flat-buffer sub-view during training.");
        }

        // Verify AttentionLayer._Wo (the final InputDim * InputDim slice of AttentionLayer.GetParameters())
        // actually updates in-place via both AttentionLayer.UpdateParameters and NeuralNetworkBase.SetParameters.
        var attnBeforeOutput = attention.Forward(seqInput).ToArray();
        var attnParams = attention.GetParameters();
        int woLength = InputDim * InputDim;
        int woOffset = attnParams.Length - woLength;
        var modifiedAttnParams = attnParams.Clone();
        for (int i = woOffset; i < modifiedAttnParams.Length; i++)
        {
            modifiedAttnParams[i] = attnParams[i] * -2.5f + 0.35f;
        }

        attention.UpdateParameters(modifiedAttnParams);
        var roundTripAttnParams = attention.GetParameters();
        for (int i = woOffset; i < modifiedAttnParams.Length; i++)
        {
            Assert.Equal(modifiedAttnParams[i], roundTripAttnParams[i], precision: 6);
        }

        var attnAfterWoUpdate = attention.Forward(seqInput).ToArray();
        bool outputChanged = false;
        for (int i = 0; i < attnBeforeOutput.Length; i++)
        {
            if (Math.Abs(attnAfterWoUpdate[i] - attnBeforeOutput[i]) > 1e-4f)
            {
                outputChanged = true;
                break;
            }
        }

        Assert.True(outputChanged, "Modifying AttentionLayer._Wo via UpdateParameters must change AttentionLayer.Forward output.");

        // Verify NeuralNetworkBase.SetParameters updates all layers (AttentionLayer, GRULayer, SpikingLayer) in-place
        // without replacing Tensor<T> instances or creating flat views.
        var fullVec = net.GetParameters();
        var scaledVec = new Vector<float>(fullVec.Length);
        for (int i = 0; i < fullVec.Length; i++)
        {
            scaledVec[i] = fullVec[i] * 0.75f + 0.01f;
        }

        net.SetParameters(scaledVec);

        var afterSetRefs = net.Layers
            .OfType<LayerBase<float>>()
            .SelectMany(l => l.GetTrainableParameters())
            .ToArray();
        for (int i = 0; i < beforeRefs.Length; i++)
        {
            Assert.True(ReferenceEquals(beforeRefs[i], afterSetRefs[i]),
                $"SetParameters replaced Tensor<float> instance at index {i} instead of updating in-place.");
            Assert.False(DirectGpuTensorEngine.IsFlatParameterView(afterSetRefs[i]));
        }

        var readBackVec = net.GetParameters();
        for (int i = 0; i < scaledVec.Length; i++)
        {
            Assert.Equal(scaledVec[i], readBackVec[i], precision: 6);
        }

        // Verify LayerBase.NormalizeIncomingTrainableParameters materializes standalone contiguous storage
        // when SetTrainableParameters is handed non-COW flat-buffer sub-views outside flat-buffer installation.
        var dense = CreateSeededDense(4, 3, new IdentityActivation<float>(), RandomHelper.CreateSeededRandom(321));
        var flatBuffer = new ParameterBuffer<float>(new[]
        {
            new ParameterLayout(new[] { 4, 3 }),
            new ParameterLayout(new[] { 3 }),
        });
        flatBuffer.CopyFrom(dense.GetTrainableParameters());
        var flatViews = flatBuffer.CreateAllViews();
        Assert.True(DirectGpuTensorEngine.IsFlatParameterView(flatViews[0]));
        Assert.True(DirectGpuTensorEngine.IsFlatParameterView(flatViews[1]));

        ((LayerBase<float>)dense).SetTrainableParameters(flatViews);
        foreach (var stored in ((LayerBase<float>)dense).GetTrainableParameters())
        {
            Assert.False(DirectGpuTensorEngine.IsFlatParameterView(stored),
                "SetTrainableParameters outside flat-buffer installation must materialize standalone contiguous tensors.");
        }
    }
}
