using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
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
public partial class StreamingExactGradClipAndCheckpointingTests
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

    private sealed class FirstSegmentDetachedSharedLayer : DenseLayer<float>
    {
        private readonly bool _detachWeightInForward;

        public FirstSegmentDetachedSharedLayer(
            Tensor<float> sharedWeights,
            Tensor<float> sharedBias,
            bool primaryOwner,
            bool detachWeightInForward)
            : base(
                sharedWeights.Shape[1],
                (IActivationFunction<float>)new TanhActivation<float>(),
                AiDotNet.Initialization.InitializationStrategies<float>.Eager)
        {
            PrimaryOwner = primaryOwner;
            _ = base.Forward(new Tensor<float>(new[] { 1, sharedWeights.Shape[0] }));
            SetTrainableParameters(new[] { sharedWeights, sharedBias });
            _detachWeightInForward = detachWeightInForward;
        }

        public bool PrimaryOwner { get; }

        public override long ParameterCount => PrimaryOwner ? base.ParameterCount : 0L;

        public override Vector<float> GetParameters()
            => PrimaryOwner ? base.GetParameters() : new Vector<float>(0);

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            if (!_detachWeightInForward)
            {
                return base.ForwardTraced(input);
            }

            var trainable = GetTrainableParameters();
            var wStopped = Engine.StopGradient(trainable[0]);
            var b = Engine.Reshape(trainable[1], new[] { 1, trainable[1].Length });
            var lin = Engine.TensorAdd(Engine.TensorMatMul(input, wStopped), b);
            return Engine.Tanh(lin);
        }
    }

    [Fact]
    public void StreamingVsEager_TrailingSingletonOutput_AlignsRank1BatchTargetIdentically()
    {
        var rng = RandomHelper.CreateSeededRandom(1616);
        var x = new Tensor<float>(new[] { BatchSize, InputDim });
        var yRank1 = new Tensor<float>(new[] { BatchSize });
        for (int b = 0; b < BatchSize; b++)
        {
            for (int d = 0; d < InputDim; d++)
            {
                x[new[] { b, d }] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }
            yRank1[b] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        static NeuralNetwork<float> CreateSingleOutputNet(int seed)
        {
            var r = RandomHelper.CreateSeededRandom(seed);
            var l0 = CreateSeededDense(InputDim, HiddenDim, new TanhActivation<float>(), r);
            var l1 = CreateSeededDense(HiddenDim, 1, new IdentityActivation<float>(), r);
            var arch = new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple,
                inputSize: InputDim,
                outputSize: 1,
                layers: new List<ILayer<float>> { l0, l1 });
            return new NeuralNetwork<float>(arch, lossFunction: new MeanSquaredErrorLoss<float>());
        }

        using var eagerNet = CreateSingleOutputNet(707);
        eagerNet.StreamingTraining = StreamingTrainingMode.ForceOff;
        var eagerSgd = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.05,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });
        eagerNet.SetBaseTrainOptimizer(eagerSgd);
        eagerNet.Train(x, yRank1);

        using var streamNet = CreateSingleOutputNet(707);
        streamNet.StreamingTraining = StreamingTrainingMode.ForceOn;
        var streamSgd = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.05,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });
        streamNet.SetBaseTrainOptimizer(streamSgd);
        streamNet.Train(x, yRank1);

        Assert.True(Math.Abs(eagerNet.GetLastLoss() - streamNet.GetLastLoss()) < 1e-6f,
            $"Streaming loss ({streamNet.GetLastLoss()}) diverged from eager loss ({eagerNet.GetLastLoss()}) on [B,1] vs [B] target.");

        var eagerParams = eagerNet.GetParameters().ToArray();
        var streamParams = streamNet.GetParameters().ToArray();
        for (int i = 0; i < eagerParams.Length; i++)
        {
            float diff = Math.Abs(eagerParams[i] - streamParams[i]);
            Assert.False(float.IsNaN(diff) || float.IsInfinity(diff));
            Assert.True(diff < 1e-5f, $"Parameter[{i}] mismatch ({diff:E4}) on [B,1] vs [B] target alignment.");
        }
    }

    [Fact]
    public void StagedGradientClipping_LargeFiniteDouble1e200_ScalesDownToMaxNormWithoutOverflow()
    {
        var sgd = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.5,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = 1.0,
            });

        var param = new Tensor<double>(new[] { 1 });
        param[0] = 10.0;
        var hugeFiniteGrad = new Tensor<double>(new[] { 1 });
        hugeFiniteGrad[0] = 1e200;

        var adapter = (AiDotNet.Training.IStagedClippingStreamingOptimizer<double>)sgd.CreateStreamingStepAdapter(
            StreamingGradientClipMode.ExactStagedGlobalNorm,
            maxGradNorm: 1.0);
        adapter.BeginStep();
        adapter.Apply(param, hugeFiniteGrad);
        adapter.EndStep();

        Assert.False(double.IsNaN(param[0]) || double.IsInfinity(param[0]));
        Assert.InRange(Math.Abs(param[0] - 9.5), 0.0, 1e-9);
    }

    [Fact]
    public void CheckpointedPersistentTape_TwoForwardsAndOmittedFirstSegmentSharedGrad_MatchesUncheckpointed()
    {
        static NeuralNetwork<float> BuildDetachedFirstSegSharedNet(int seed)
        {
            var rng = RandomHelper.CreateSeededRandom(seed);
            var sharedW = new Tensor<float>(new[] { HiddenDim, HiddenDim });
            var sharedB = new Tensor<float>(new[] { HiddenDim });
            for (int i = 0; i < sharedW.Length; i++) sharedW[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
            for (int i = 0; i < sharedB.Length; i++) sharedB[i] = (float)(rng.NextDouble() * 0.1 - 0.05);

            var l0 = CreateSeededDense(InputDim, HiddenDim, new TanhActivation<float>(), rng);
            var l1 = new FirstSegmentDetachedSharedLayer(sharedW, sharedB, primaryOwner: true, detachWeightInForward: true);
            var l2 = CreateSeededDense(HiddenDim, HiddenDim, new TanhActivation<float>(), rng);
            var l3 = new FirstSegmentDetachedSharedLayer(sharedW, sharedB, primaryOwner: false, detachWeightInForward: false);
            var l4 = CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rng);

            var arch = new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple,
                inputSize: InputDim,
                outputSize: OutputDim,
                layers: new List<ILayer<float>> { l0, l1, l2, l3, l4 });
            return new NeuralNetwork<float>(arch, lossFunction: new MeanSquaredErrorLoss<float>());
        }

        var dataRng = RandomHelper.CreateSeededRandom(1314);
        var x1 = new Tensor<float>(new[] { BatchSize, InputDim });
        var x2 = new Tensor<float>(new[] { BatchSize, InputDim });
        for (int i = 0; i < x1.Length; i++)
        {
            x1[i] = (float)(dataRng.NextDouble() * 2.0 - 1.0);
            x2[i] = (float)(dataRng.NextDouble() * 2.0 - 1.0);
        }

        using var refNet = BuildDetachedFirstSegSharedNet(901);
        using var ckptNet = BuildDetachedFirstSegSharedNet(901);
        ckptNet.SetGradientCheckpointingSegmentSize(2, autoWhenZero: false);

        var engine = AiDotNetEngine.Current;
        var refSources = refNet.CollectModelTrainableTensors();
        var ckptSources = ckptNet.CollectModelTrainableTensors();
        Assert.Equal(refSources.Count, ckptSources.Count);

        Dictionary<Tensor<float>, Tensor<float>> refGrads;
        using (var refTape = new GradientTape<float>(new GradientTapeOptions { Persistent = true }))
        {
            var y1 = refNet.ForwardForTraining(x1);
            var y2 = refNet.ForwardForTraining(x2);
            var sum = engine.ReduceSum(engine.TensorAdd(y1, y2), null);
            refGrads = refTape.ComputeGradients(sum, refSources);
        }

        Dictionary<Tensor<float>, Tensor<float>> ckptGrads;
        using (var ckptTape = new GradientTape<float>(new GradientTapeOptions { Persistent = true }))
        {
            var y1 = ckptNet.ForwardForTraining(x1);
            var y2 = ckptNet.ForwardForTraining(x2);
            var sum = engine.ReduceSum(engine.TensorAdd(y1, y2), null);
            ckptGrads = ckptTape.ComputeGradients(sum, ckptSources);
        }

        var ckptSharedW = ((LayerBase<float>)ckptNet.Layers[1]).GetTrainableParameters()[0];
        var refSharedW = ((LayerBase<float>)refNet.Layers[1]).GetTrainableParameters()[0];
        Assert.True(refGrads.ContainsKey(refSharedW));
        Assert.True(ckptGrads.ContainsKey(ckptSharedW), "First-touch segment omitted shared weight from emission when absent from segGrads.");
        Assert.Contains(refGrads[refSharedW].ToArray(), v => Math.Abs(v) > 1e-5f);

        for (int s = 0; s < refSources.Count; s++)
        {
            var rg = refGrads[refSources[s]].ToArray();
            var cg = ckptGrads[ckptSources[s]].ToArray();
            Assert.Equal(rg.Length, cg.Length);
            for (int i = 0; i < rg.Length; i++)
            {
                float d = Math.Abs(rg[i] - cg[i]);
                Assert.False(float.IsNaN(d) || float.IsInfinity(d));
                Assert.True(d < 1e-5f, $"Persistent two-forward checkpoint gradient mismatch at param {s}[{i}]: {d:E4}.");
            }
        }
    }

    [Fact]
    public void NormalizeIncomingTrainableParameters_SharedSliceTieAndCountValidation_PreserveIdentityAndRejectSafely()
    {
        var rng = RandomHelper.CreateSeededRandom(2930);
        var layerA = CreateSeededDense(4, 3, new IdentityActivation<float>(), rng);
        var layerB = CreateSeededDense(4, 3, new IdentityActivation<float>(), rng);

        var flatBuffer = new ParameterBuffer<float>(new[]
        {
            new ParameterLayout(new[] { 4, 3 }),
            new ParameterLayout(new[] { 3 }),
            new ParameterLayout(new[] { 3 }),
        });
        var views = flatBuffer.CreateAllViews();
        var sharedWeightSlice = views[0];
        var biasSliceA = views[1];
        var biasSliceB = views[2];
        for (int i = 0; i < sharedWeightSlice.Length; i++)
        {
            sharedWeightSlice[i] = i + 1f;
        }

        ((LayerBase<float>)layerA).SetTrainableParameters(new[] { sharedWeightSlice, biasSliceA });
        ((LayerBase<float>)layerB).SetTrainableParameters(new[] { sharedWeightSlice, biasSliceB });

        var paramsA = ((LayerBase<float>)layerA).GetTrainableParameters();
        var paramsB = ((LayerBase<float>)layerB).GetTrainableParameters();
        Assert.False(DirectGpuTensorEngine.IsFlatParameterView(paramsA[0]));
        Assert.True(ReferenceEquals(paramsA[0], paramsB[0]),
            "Shared non-COW slice installed on two layers must normalize to the same standalone Tensor<T> reference.");
        Assert.False(ReferenceEquals(paramsA[1], paramsB[1]),
            "Distinct non-COW slices must normalize to distinct standalone Tensor<T> references.");

        var originalWeightRef = paramsA[0];
        Assert.Throws<ArgumentException>(() => ((LayerBase<float>)layerA).SetTrainableParameters(new[] { sharedWeightSlice }));
        Assert.True(ReferenceEquals(originalWeightRef, ((LayerBase<float>)layerA).GetTrainableParameters()[0]));

        var trainX = new Tensor<float>(new[] { 1, 4 });
        for (int i = 0; i < trainX.Length; i++) trainX[i] = 1f;
        var trainY = new Tensor<float>(new[] { 1, 3 });
        for (int i = 0; i < trainY.Length; i++) trainY[i] = -5f;
        _ = AiDotNet.Training.TapeTrainingStep<float>.Step(
            new ITrainableLayer<float>[] { layerA },
            trainX,
            trainY,
            0.25f,
            layerA.Forward,
            (pred, tgt) => new MeanSquaredErrorLoss<float>().ComputeTapeLoss(pred, tgt));
        Assert.NotEqual(1f, paramsA[0][0]);

        var layerC = CreateSeededDense(4, 3, new IdentityActivation<float>(), rng);
        ((LayerBase<float>)layerC).SetTrainableParameters(new[] { sharedWeightSlice, biasSliceB });
        var paramsC = ((LayerBase<float>)layerC).GetTrainableParameters();
        Assert.False(ReferenceEquals(paramsA[0], paramsC[0]),
            "Re-installing an un-mutated slice after the previously normalized standalone tensor mutated must allocate a fresh standalone copy.");
        Assert.Equal(1f, paramsC[0][0], precision: 6);
        Assert.Equal(2f, paramsC[0][1], precision: 6);
    }

    [Fact]
    public void StreamingStepAdapter_SubsetCallbacksAndDuplicateCoalescing_PreserveMomentOrderAcrossCheckpointRoundTrip()
    {
        var paramA = new Tensor<float>(new[] { 4 });
        var paramB = new Tensor<float>(new[] { 7 });
        for (int i = 0; i < paramA.Length; i++) paramA[i] = 0.2f * (i + 1);
        for (int i = 0; i < paramB.Length; i++) paramB[i] = -0.15f * (i + 1);

        var gradA = new Tensor<float>(new[] { 4 });
        var gradB = new Tensor<float>(new[] { 7 });
        for (int i = 0; i < gradA.Length; i++) gradA[i] = 0.3f + 0.05f * i;
        for (int i = 0; i < gradB.Length; i++) gradB[i] = -0.25f + 0.04f * i;

        var refAdam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.02,
                EnableGradientClipping = false,
            });
        var refParamA = paramA.Clone();
        var refParamB = paramB.Clone();
        var refDict = new Dictionary<Tensor<float>, Tensor<float>>(TensorReferenceComparer<Tensor<float>>.Instance)
        {
            [refParamA] = gradA.Clone(),
            [refParamB] = gradB.Clone(),
        };
        refAdam.Step(new TapeStepContext<float>(new[] { refParamA, refParamB }, refDict, 0f));

        var streamAdam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.02,
                EnableGradientClipping = false,
            });
        var adapter = (AiDotNet.Training.IStagedClippingStreamingOptimizer<float>)streamAdam.CreateStreamingStepAdapter();
        adapter.ConfigureStagedClipping(null, 0.0);
        adapter.RegisterStepParameterOrder(new[] { paramA, paramB });
        adapter.BeginStep();
        adapter.Apply(paramB, gradB.Clone());
        adapter.Apply(paramA, gradA.Clone());
        adapter.EndStep();

        byte[] payload = streamAdam.Serialize();
        var resumedAdam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.02,
                EnableGradientClipping = false,
            });
        resumedAdam.Deserialize(payload);

        var resumedParamA = paramA.Clone();
        var resumedParamB = paramB.Clone();
        var step2DictRef = new Dictionary<Tensor<float>, Tensor<float>>(TensorReferenceComparer<Tensor<float>>.Instance)
        {
            [refParamA] = gradA.Clone(),
            [refParamB] = gradB.Clone(),
        };
        var step2DictResumed = new Dictionary<Tensor<float>, Tensor<float>>(TensorReferenceComparer<Tensor<float>>.Instance)
        {
            [resumedParamA] = gradA.Clone(),
            [resumedParamB] = gradB.Clone(),
        };
        refAdam.Step(new TapeStepContext<float>(new[] { refParamA, refParamB }, step2DictRef, 0f));
        resumedAdam.Step(new TapeStepContext<float>(new[] { resumedParamA, resumedParamB }, step2DictResumed, 0f));

        for (int i = 0; i < refParamA.Length; i++)
            Assert.InRange(Math.Abs(refParamA[i] - resumedParamA[i]), 0f, 1e-6f);
        for (int i = 0; i < refParamB.Length; i++)
            Assert.InRange(Math.Abs(refParamB[i] - resumedParamB[i]), 0f, 1e-6f);

        var normCheckSgd = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.1,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });
        normCheckSgd.ComputeGradientNormEveryStep = true;
        var dupParam = new Tensor<float>(new[] { 1 });
        dupParam[0] = 5f;
        var gPos = new Tensor<float>(new[] { 1 }); gPos[0] = 3f;
        var gNeg = new Tensor<float>(new[] { 1 }); gNeg[0] = -3f;
        var dupAdapter = (AiDotNet.Training.IStagedClippingStreamingOptimizer<float>)normCheckSgd.CreateStreamingStepAdapter();
        dupAdapter.ConfigureStagedClipping(null, 0.0);
        dupAdapter.RegisterStepParameterOrder(new[] { dupParam });
        dupAdapter.BeginStep();
        dupAdapter.ApplyBatch(new[] { dupParam, dupParam }, new[] { gPos, gNeg });
        dupAdapter.EndStep();
        Assert.Equal(5f, dupParam[0], precision: 6);
        Assert.Equal(0.0, normCheckSgd.LastStepGradientNorm ?? -1.0, precision: 8);
    }

    [Fact]
    public async Task BuilderStreamingMemoryRestore_BfgsResolver_AndBatchNormTwoPassFallback_WorkCleanly()
    {
        var (sampleX, sampleY, stackedX, stackedY) = CreateCalmThen50xSpikeDataset(seed: 4455);
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleX.Length,
            (idx, _) => Task.FromResult((sampleX[idx], sampleY[idx])),
            BatchSize);

        using var net = CreateMultiSegmentMlp(seed: 919, maxGradNorm: 0.4);
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(net)
            .ConfigureOptimizer(CreateOptimizerByName("AdamW", epochs: 1, maxGradNorm: 0.4))
            .ConfigureDataLoader(loader)
            .ConfigureGradientCheckpointing(new GradientCheckpointingOptions
            {
                Enabled = true,
                CheckpointEveryNLayers = 1,
            })
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 7,
                MaxSteps = 1,
            });

        _ = await builder.BuildAsync();
        Assert.Equal(1, net.GradientCheckpointingSegmentSize);

        _ = await builder.ConfigureMemoryManagement(null).BuildAsync();
        Assert.Equal(0, net.GradientCheckpointingSegmentSize);

        var bfgs = new BFGSOptimizer<float, Tensor<float>, Tensor<float>>(null);
        Assert.False(AiDotNet.Training.StreamingOptimizerResolver<float>.SupportsFullPrecision(bfgs, useStreamingDefaults: false));
        var resolvedBfgsStream = AiDotNet.Training.StreamingOptimizerResolver<float>.Create(bfgs, false, 1e-3, 0.0, fullPrecision: true);
        Assert.IsType<AiDotNet.Training.StreamingLBFGS<float>>(resolvedBfgsStream);

        var bnRef = new BatchNormalizationLayer<float>(HiddenDim);
        var bnCand = new BatchNormalizationLayer<float>(HiddenDim);
        var rngA = RandomHelper.CreateSeededRandom(333);
        var rngB = RandomHelper.CreateSeededRandom(333);
        var bnArchRef = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputSize: InputDim, outputSize: OutputDim,
            layers: new List<ILayer<float>>
            {
                CreateSeededDense(InputDim, HiddenDim, new IdentityActivation<float>(), rngA),
                bnRef,
                CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rngA),
            });
        var bnArchCand = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputSize: InputDim, outputSize: OutputDim,
            layers: new List<ILayer<float>>
            {
                CreateSeededDense(InputDim, HiddenDim, new IdentityActivation<float>(), rngB),
                bnCand,
                CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rngB),
            });

        using var bnEagerNet = new NeuralNetwork<float>(bnArchRef, lossFunction: new MeanSquaredErrorLoss<float>());
        bnEagerNet.StreamingTraining = StreamingTrainingMode.ForceOff;
        bnEagerNet.SetBaseTrainOptimizer(CreateOptimizerByName("SGD", epochs: 1));

        using var bnTwoPassNet = new NeuralNetwork<float>(bnArchCand, lossFunction: new MeanSquaredErrorLoss<float>());
        bnTwoPassNet.StreamingTraining = StreamingTrainingMode.ForceOn;
        bnTwoPassNet.StreamingGradientClipMode = StreamingGradientClipMode.ExactTwoPassCheckpointed;
        bnTwoPassNet.SetGradientCheckpointingSegmentSize(1, autoWhenZero: false);
        bnTwoPassNet.SetBaseTrainOptimizer(CreateOptimizerByName("SGD", epochs: 1));

        var batchX = GatherFirstBatch(stackedX);
        var batchY = GatherFirstBatch(stackedY);
        bnEagerNet.Train(batchX, batchY);
        bnTwoPassNet.Train(batchX, batchY);
        Assert.Equal(StreamingGradientClipMode.ExactStagedGlobalNorm, bnTwoPassNet.LastSelectedStreamingClipMode);

        var refMean = bnRef.GetRunningMean().ToArray();
        var candMean = bnCand.GetRunningMean().ToArray();
        for (int i = 0; i < refMean.Length; i++)
        {
            Assert.InRange(Math.Abs(refMean[i] - candMean[i]), 0f, 1e-5f);
        }
    }

    private static Tensor<float> GatherFirstBatch(Tensor<float> stacked)
    {
        int cols = stacked.Shape[1];
        var slice = new Tensor<float>(new[] { BatchSize, cols });
        for (int r = 0; r < BatchSize; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                slice[new[] { r, c }] = stacked[new[] { r, c }];
            }
        }
        return slice;
    }

    [Fact]
    public void FoundationRetention_LayerDeferredRecovery_SpikingScope_AndReadonlyGenerator_RegressionsPass()
    {
        using var net = new NeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 3, outputSize: 2, layers: new List<ILayer<float>> { new DenseLayer<float>(2) }));
        var nnBaseType = typeof(NeuralNetworkBase<float>);
        var beginMethod = nnBaseType.GetMethod("BeginStreamingGradientRetention",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        var retainMethod = nnBaseType.GetMethod("RetainStreamingGradient",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        var retainedField = nnBaseType.GetField("_retainedStreamingGrads",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        Assert.NotNull(beginMethod);
        Assert.NotNull(retainMethod);
        Assert.NotNull(retainedField);

        var source = new Tensor<float>(new[] { 2, 3 });
        source.Fill(2f);
        var destination = new Tensor<float>(new[] { 2, 3 });
        beginMethod?.Invoke(net, null);
        retainMethod?.Invoke(net, new object[] { destination, source });
        var retainedDict = retainedField?.GetValue(net) as Dictionary<Tensor<float>, Tensor<float>>;
        var verifiedDict = retainedDict ?? throw new InvalidOperationException("Expected _retainedStreamingGrads to be non-null.");
        Assert.True(verifiedDict.ContainsKey(destination));
        Assert.All(verifiedDict[destination].ToArray(), v => Assert.Equal(2f, v));

        var spiking = new SpikingLayer<float>(2, 2, SpikingNeuronType.LeakyIntegrateAndFire);
        Assert.Throws<ArgumentException>(() => spiking.UpdateParameters(new Vector<float>(7)));
        var spkIn = new Tensor<float>(new[] { 2 });
        spkIn[0] = 1.2f; spkIn[1] = 0.9f;
        var spkTarget = new Tensor<float>(new[] { 2 });
        spkTarget[0] = 1f; spkTarget[1] = 0f;
        for (int step = 0; step < 3; step++)
        {
            float stepLoss = AiDotNet.Training.TapeTrainingStep<float>.Step(
                new ITrainableLayer<float>[] { spiking },
                spkIn,
                spkTarget,
                0.01f,
                spiking.Forward,
                (pred, tgt) => new MeanSquaredErrorLoss<float>().ComputeTapeLoss(pred, tgt));
            Assert.False(float.IsNaN(stepLoss) || float.IsInfinity(stepLoss));
        }

        var freshGru = new GRULayer<float>(hiddenSize: 2, returnSequences: false);
        var emptyGruSnapshot = freshGru.GetParameters();
        Assert.Equal(0, emptyGruSnapshot.Length);
        freshGru.UpdateParameters(emptyGruSnapshot);

        freshGru.UpdateParameters(new Vector<float>(23));
        Assert.ThrowsAny<ArgumentException>(() => freshGru.Forward(new Tensor<float>(new[] { 1, 2, 1 })));
        freshGru.UpdateParameters(new Vector<float>(24));
        var gruRecovered = freshGru.Forward(new Tensor<float>(new[] { 1, 2, 1 }));
        Assert.Equal(2, gruRecovered.Length);

        var freshAttn = new AttentionLayer<float>(2, (IActivationFunction<float>?)null);
        freshAttn.UpdateParameters(new Vector<float>(23));
        Assert.ThrowsAny<ArgumentException>(() => freshAttn.Forward(new Tensor<float>(new[] { 1, 2, 3 })));
        var validAttnParams = new Vector<float>(24);
        for (int i = 0; i < validAttnParams.Length; i++) validAttnParams[i] = 0.1f * (i + 1);
        freshAttn.UpdateParameters(validAttnParams);
        var attnInput = new Tensor<float>(new[] { 1, 2, 3 });
        for (int i = 0; i < attnInput.Length; i++) attnInput[i] = 0.2f * (i + 1);
        using (var tape = new GradientTape<float>())
        {
            var attnOut = freshAttn.Forward(attnInput);
            var loss = AiDotNetEngine.Current.ReduceSum(attnOut, null);
            var attnGrads = tape.ComputeGradients(loss, freshAttn.GetTrainableParameters());
            freshAttn.ScatterParameterGradients(attnGrads);
        }
        Assert.Contains(freshAttn.GetParameterGradients().ToArray(), g => Math.Abs(g) > 0f);
        freshAttn.ClearGradients();
        Assert.All(freshAttn.GetParameterGradients().ToArray(), g => Assert.Equal(0f, g));

        var backingBuf = new ParameterBuffer<float>(new[]
        {
            new ParameterLayout(new[] { 2 }),
            new ParameterLayout(new[] { 2, 2 }),
        });
        var backingViews = backingBuf.CreateAllViews();
        var readonlyView = backingViews[1];
        for (int i = 0; i < readonlyView.Length; i++) readonlyView[i] = 0.5f * (i + 1);
        var roLayer = new ReadonlyViewParameterTestLayer(readonlyView);
        Assert.Single(roLayer.GetTrainableParameters());
        roLayer.SetTrainableParameters(roLayer.GetTrainableParameters());
        Assert.True(ReferenceEquals(roLayer.DirectReadonlyField, roLayer.GetTrainableParameters()[0]));
    }

    [Fact]
    public void BfgsStreamingStagedClipping_AndIdempotentEndStep_WorkCleanly()
    {
        const double maxNorm = 0.25;
        const double lr = 0.05;
        var rng = RandomHelper.CreateSeededRandom(7373);
        var spikeInput = new Tensor<float>(new[] { BatchSize, InputDim });
        var spikeTarget = new Tensor<float>(new[] { BatchSize, OutputDim });
        for (int i = 0; i < spikeInput.Length; i++) spikeInput[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < spikeTarget.Length; i++) spikeTarget[i] = 250.0f;

        using var bfgsModel = CreateMultiSegmentMlp(seed: 8080, maxGradNorm: maxNorm);
        bfgsModel.StreamingTraining = StreamingTrainingMode.ForceOn;
        bfgsModel.StreamingGradientClipMode = StreamingGradientClipMode.ExactStagedGlobalNorm;
        bfgsModel.EnableGradientCheckpointing(segmentSize: 1);
        var bfgsOpt = new BFGSOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new BFGSOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = lr,
                MaxIterations = 1,
                EnableGradientClipping = false,
            });
        bfgsModel.SetBaseTrainOptimizer(bfgsOpt);

        var beforeBfgs = bfgsModel.GetParameters().ToArray();
        bfgsModel.Train(spikeInput, spikeTarget);
        var afterBfgs = bfgsModel.GetParameters().ToArray();

        double deltaSq = 0.0;
        for (int i = 0; i < beforeBfgs.Length; i++)
        {
            Assert.False(float.IsNaN(afterBfgs[i]) || float.IsInfinity(afterBfgs[i]));
            double d = afterBfgs[i] - beforeBfgs[i];
            deltaSq += d * d;
        }
        double deltaNorm = Math.Sqrt(deltaSq);
        Assert.True(deltaNorm > 1e-4, "BFGS streaming step should make a non-trivial clipped update.");
        Assert.True(deltaNorm <= lr * maxNorm * 1.02,
            $"BFGS streaming step under ExactStagedGlobalNorm exceeded lr * maxNorm ({lr * maxNorm:F6}): actual deltaNorm = {deltaNorm:F6}.");

        using var lbfgs = new AiDotNet.Training.StreamingLBFGS<float>(learningRate: 0.1);
        var pLbfgs = new Tensor<float>(new[] { 2 }); pLbfgs[0] = 1f; pLbfgs[1] = 2f;
        var gLbfgs = new Tensor<float>(new[] { 2 }); gLbfgs[0] = 30f; gLbfgs[1] = 40f;
        lbfgs.ConfigureStagedClipping(StreamingGradientClipMode.ExactStagedGlobalNorm, maxGradNorm: 5.0);
        lbfgs.BeginStep();
        lbfgs.Apply(pLbfgs, gLbfgs);
        lbfgs.EndStep();
        float afterFirstEnd0 = pLbfgs[0];
        float afterFirstEnd1 = pLbfgs[1];
        lbfgs.EndStep();
        Assert.Equal(afterFirstEnd0, pLbfgs[0], precision: 6);
        Assert.Equal(afterFirstEnd1, pLbfgs[1], precision: 6);
        Assert.Equal(1f - 0.1f * 3f, pLbfgs[0], precision: 4);
        Assert.Equal(2f - 0.1f * 4f, pLbfgs[1], precision: 4);

        using var cg = new AiDotNet.Training.StreamingConjugateGradient<float>(learningRate: 0.1);
        var pCg = new Tensor<float>(new[] { 2 }); pCg[0] = 1f; pCg[1] = 2f;
        var gCg = new Tensor<float>(new[] { 2 }); gCg[0] = 30f; gCg[1] = 40f;
        cg.ConfigureStagedClipping(StreamingGradientClipMode.ExactStagedGlobalNorm, maxGradNorm: 5.0);
        cg.BeginStep();
        cg.Apply(pCg, gCg);
        cg.EndStep();
        float cgFirst0 = pCg[0];
        cg.EndStep();
        Assert.Equal(cgFirst0, pCg[0], precision: 6);
        Assert.Equal(1f - 0.1f * 3f, pCg[0], precision: 4);

        Assert.ThrowsAny<ArgumentException>(() =>
            new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { MaxSteps = -2 }.Validate());
    }

    private sealed class GroupedClippingTestNetwork : NeuralNetwork<float>
    {
        private readonly bool _splitPerLayerGroups;

        public GroupedClippingTestNetwork(
            NeuralNetworkArchitecture<float> architecture,
            bool splitPerLayerGroups)
            : base(architecture, lossFunction: new MeanSquaredErrorLoss<float>())
        {
            _splitPerLayerGroups = splitPerLayerGroups;
        }

        protected override IReadOnlyList<IReadOnlyList<Tensor<float>>>? GradientClippingGroups(
            IReadOnlyList<Tensor<float>> trainableParameters)
        {
            if (!_splitPerLayerGroups)
            {
                return new IReadOnlyList<Tensor<float>>[] { trainableParameters };
            }

            var groups = new List<IReadOnlyList<Tensor<float>>>(Layers.Count);
            for (int i = 0; i < Layers.Count; i++)
            {
                if (Layers[i] is LayerBase<float> lb)
                {
                    groups.Add(lb.GetTrainableParameters());
                }
            }
            return groups;
        }
    }

    [Fact]
    public async Task TrainWithTape_CreditRuleMultiGroupClipping_ClipsEachGroupIndependentlyAndSkipsOptimizerGlobalReclip()
    {
        const double maxNorm = 1.0;
        const double lr = 0.1;

        static NeuralNetworkArchitecture<float> CreateTwoLayerArch(int seed)
        {
            var r = RandomHelper.CreateSeededRandom(seed);
            var l0 = CreateSeededDense(InputDim, HiddenDim, new TanhActivation<float>(), r);
            var l1 = CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), r);
            return new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple,
                inputSize: InputDim,
                outputSize: OutputDim,
                layers: new List<ILayer<float>> { l0, l1 });
        }

        var rng = RandomHelper.CreateSeededRandom(5252);
        var x = new Tensor<float>(new[] { 8, InputDim });
        var ySpike = new Tensor<float>(new[] { 8, OutputDim });
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 1.6 - 0.8);
        for (int i = 0; i < ySpike.Length; i++) ySpike[i] = 120.0f;

        using var multiGroupNet = new GroupedClippingTestNetwork(CreateTwoLayerArch(4141), splitPerLayerGroups: true);
        using var singleGroupFallbackNet = new GroupedClippingTestNetwork(CreateTwoLayerArch(4141), splitPerLayerGroups: false);
        using var baselineNet = new NeuralNetwork<float>(CreateTwoLayerArch(4141), lossFunction: new MeanSquaredErrorLoss<float>());

        var optMulti = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = lr,
                MaxIterations = 1,
                BatchSize = 8,
                UseAdaptiveLearningRate = false,
                UseAdaptiveMomentum = false,
                InitialMomentum = 0.0,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = maxNorm,
            });
        var optSingle = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = lr,
                MaxIterations = 1,
                BatchSize = 8,
                UseAdaptiveLearningRate = false,
                UseAdaptiveMomentum = false,
                InitialMomentum = 0.0,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = maxNorm,
            });
        var optBase = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = lr,
                MaxIterations = 1,
                BatchSize = 8,
                UseAdaptiveLearningRate = false,
                UseAdaptiveMomentum = false,
                InitialMomentum = 0.0,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = maxNorm,
            });

        var beforeMulti = multiGroupNet.GetParameters().ToArray();
        var beforeSingle = singleGroupFallbackNet.GetParameters().ToArray();

        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(multiGroupNet)
            .ConfigureCreditRule(AiDotNet.NeuralNetworks.CreditAssignment.CreditRules.DirectFeedbackAlignment<float>(seed: 42))
            .ConfigureOptimizer(optMulti)
            .BuildAsync(x, ySpike);

        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(singleGroupFallbackNet)
            .ConfigureCreditRule(AiDotNet.NeuralNetworks.CreditAssignment.CreditRules.DirectFeedbackAlignment<float>(seed: 42))
            .ConfigureOptimizer(optSingle)
            .BuildAsync(x, ySpike);

        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(baselineNet)
            .ConfigureCreditRule(AiDotNet.NeuralNetworks.CreditAssignment.CreditRules.DirectFeedbackAlignment<float>(seed: 42))
            .ConfigureOptimizer(optBase)
            .BuildAsync(x, ySpike);

        var afterMulti = multiGroupNet.GetParameters().ToArray();
        var afterSingle = singleGroupFallbackNet.GetParameters().ToArray();
        var afterBase = baselineNet.GetParameters().ToArray();

        int layer0ParamCount = (int)multiGroupNet.Layers[0].ParameterCount;
        double group0GradNormSq = 0.0;
        double group1GradNormSq = 0.0;
        for (int i = 0; i < afterMulti.Length; i++)
        {
            double effectiveGrad = (beforeMulti[i] - afterMulti[i]) / lr;
            if (i < layer0ParamCount) group0GradNormSq += effectiveGrad * effectiveGrad;
            else group1GradNormSq += effectiveGrad * effectiveGrad;
        }

        double group0Norm = Math.Sqrt(group0GradNormSq);
        double group1Norm = Math.Sqrt(group1GradNormSq);
        double combinedMultiNorm = Math.Sqrt(group0GradNormSq + group1GradNormSq);
        Assert.InRange(group0Norm, 0.99, 1.01);
        Assert.InRange(group1Norm, 0.99, 1.01);
        Assert.True(combinedMultiNorm > 1.35,
            $"Expected independent 2-group norm sqrt(2) > 1.35 without global re-clip, got {combinedMultiNorm:F6}.");

        // Single-group fallback (GradientClippingGroups count == 1) must match ungrouped global clipping bit-for-bit.
        double singleGlobalNormSq = 0.0;
        for (int i = 0; i < afterSingle.Length; i++)
        {
            Assert.InRange(Math.Abs(afterSingle[i] - afterBase[i]), 0f, 1e-6f);
            double effectiveGrad = (beforeSingle[i] - afterSingle[i]) / lr;
            singleGlobalNormSq += effectiveGrad * effectiveGrad;
        }
        Assert.InRange(Math.Sqrt(singleGlobalNormSq), 0.99, 1.01);
    }
}

[ElementWiseShape]
[AutoParameters]
internal sealed partial class ReadonlyViewParameterTestLayer : LayerBase<float>
{
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<float> _readonlyWeights;

    public ReadonlyViewParameterTestLayer(Tensor<float> readonlyWeights)
        : base(new[] { readonlyWeights.Shape[0] }, new[] { readonlyWeights.Shape[1] }, (IActivationFunction<float>)new IdentityActivation<float>())
    {
        _readonlyWeights = readonlyWeights;
    }

    public override bool SupportsTraining => true;

    public Tensor<float> DirectReadonlyField => _readonlyWeights;

    public override void ResetState()
    {
    }

    protected override Tensor<float> ForwardTraced(Tensor<float> input)
        => Engine.TensorMatMul(input, _readonlyWeights);
}
