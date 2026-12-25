using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NER.Options;
using AiDotNet.NER.SequenceLabeling;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.FrameInterpolation;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// An optimizer handed to a network's constructor clips as its options say when the network trains through
/// <c>Train</c>. The network clips at norm 1 unless told otherwise, and that default used to override every looser
/// setting: <c>MaxGradientNorm</c> 5 and clipping switched off both trained at norm 1. One plain SGD step moves the
/// weights by the learning rate times the gradient it was given, so the move shows the norm that was applied.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public sealed class ConstructorOptimizerClippingTests : IDisposable
{
    private readonly IEngine _originalEngine = AiDotNetEngine.Current;

    public ConstructorOptimizerClippingTests() => AiDotNetEngine.Current = new CpuEngine();

    public void Dispose() => AiDotNetEngine.Current = _originalEngine;

    private const double LearningRate = 1e-6;
    private const double Tolerance = 1e-4;

    [Theory]
    [InlineData("feed-forward", true, StreamingTrainingMode.ForceOff)]
    [InlineData("feed-forward", false, StreamingTrainingMode.ForceOff)]
    [InlineData("feed-forward", false, StreamingTrainingMode.ForceOn)]
    [InlineData("MOMENT", true, StreamingTrainingMode.ForceOff)]
    [InlineData("MOMENT", false, StreamingTrainingMode.ForceOff)]
    public void Train_ClipsAtTheNormTheOptimizerStates(string model, bool compile, StreamingTrainingMode streaming)
    {
        double Applied(Action<StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>> configure)
            => AppliedNorm(model, configure, compile, streaming);

        double unclipped = Applied(o => o.EnableGradientClipping = false);
        Assert.True(unclipped > 10.0, $"The gradient's norm {unclipped:R} is too small for a clip at 5 to act.");
        AssertClose(unclipped, Applied(o => o.MaxGradientNorm = 1e9));

        // Looser than the network's default, equal to it, and tighter.
        AssertClose(5.0, Applied(o => o.MaxGradientNorm = 5.0));
        AssertClose(1.0, Applied(o => o.MaxGradientNorm = 1.0));
        AssertClose(0.1, Applied(o => o.MaxGradientNorm = 0.1));

        // Options that say nothing about clipping keep clipping at 1.
        AssertClose(1.0, Applied(_ => { }));
    }

    [Theory]
    [InlineData(true, 0.5, 0.5)]
    [InlineData(false, 0.5, 0.5)]
    [InlineData(true, 1.0, 1.0)] // equal to the default, but chosen
    [InlineData(false, 1.0, 1.0)]
    [InlineData(true, 8.0, 5.0)]
    [InlineData(false, 8.0, 5.0)]
    public void Train_AppliesTheSmallerNorm_WhenTheNetworksOptionsStateOneToo(bool compile, double networkNorm, double expected)
    {
        AssertClose(expected, AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile,
            StreamingTrainingMode.ForceOff, networkNorm: networkNorm));
    }

    [Fact]
    public void CopiedAndClonedOptions_RememberWhetherTheNormWasAssigned()
    {
        var untouched = new FeedForwardNeuralNetworkOptions();
        var assigned = new FeedForwardNeuralNetworkOptions { MaxGradNorm = 1.0 };
        Assert.Equal(untouched.MaxGradNorm, assigned.MaxGradNorm);
        Assert.False(untouched.MaxGradNormWasSet);
        Assert.True(assigned.MaxGradNormWasSet);
        Assert.False(Cloned(untouched).MaxGradNormWasSet);
        Assert.True(Cloned(assigned).MaxGradNormWasSet);

        // A copy constructor assigns the property too.
        Assert.False(new VoxelCNNOptions(new VoxelCNNOptions()).MaxGradNormWasSet);
        Assert.True(new VoxelCNNOptions(new VoxelCNNOptions { MaxGradNorm = 1.0 }).MaxGradNormWasSet);
    }

    private static FeedForwardNeuralNetworkOptions Cloned(FeedForwardNeuralNetworkOptions options)
        => Assert.IsType<FeedForwardNeuralNetworkOptions>(AiDotNet.Models.CloneEngine.CopyConfiguration(options));

    [Fact(Timeout = 120000)]
    public async Task ShardedTraining_ClipsByTheNormOfAllTheGradients()
    {
        // Each process updates its own part of the weights. Clipping a part by its own norm would let the whole move by
        // more than 5, by up to 5 times the root of the number of processes.
        const int processes = 2;
        string group = "sharded_clip_" + Guid.NewGuid().ToString("N");
        var norms = await Task.WhenAll(Enumerable.Range(0, processes).Select(rank => Task.Factory.StartNew(
            () => ShardedNorm(rank, processes, group), CancellationToken.None, TaskCreationOptions.LongRunning,
            TaskScheduler.Default)));
        Assert.All(norms, norm => AssertClose(5.0, norm));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Train_KeepsTheOptimizersNorm_AfterTheOptimizerIsAttachedToTheNetwork(bool compile)
    {
        AssertClose(5.0, AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile,
            StreamingTrainingMode.ForceOff, attach: true));
    }

    /// <summary>
    /// An optimizer the model builds for itself counts as much as one the caller hands over: a BiLSTM-CRF's own descent
    /// steps clip at 5, as in its paper, on its CRF objective and on the plain loss.
    /// </summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void Train_ClipsAtTheNormOfTheOptimizerTheModelBuilt(bool useCrf, bool compile)
    {
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            using var network = new BiLSTMCRF<double>(
                new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.SequenceClassification,
                    inputHeight: 8, inputWidth: 6, outputSize: 5),
                new BiLSTMCRFOptions
                {
                    EmbeddingDimension = 6, HiddenDimension = 8, NumLSTMLayers = 1, NumLabels = 5, MaxSequenceLength = 8,
                    LabelNames = new[] { "O", "A", "B", "C", "D" }, DropoutRate = 0.0, UseCRF = useCrf, LearningRate = LearningRate,
                });
            var tokens = new Tensor<double>(new[] { 8, 6 });
            var labels = new Tensor<double>(new[] { 8 });
            for (int i = 0; i < tokens.Length; i++) tokens.SetFlat(i, 200.0 * Math.Sin(1.7 * i));
            for (int i = 0; i < labels.Length; i++) labels.SetFlat(i, i % 5);

            network.Predict(tokens);
            var before = network.GetParameters().ToArray();
            network.Train(tokens, labels);
            var after = network.GetParameters().ToArray();
            AssertClose(5.0, Math.Sqrt(before.Zip(after, (x, y) => (y - x) * (y - x)).Sum()) / LearningRate);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }

    /// <summary>
    /// The clip norm the paper's training code uses, 0 for none: 5 in Lample et al. 2016 and Ma and Hovy 2016, none in the
    /// released BasicVSR and IFRNet training code. These models used to train at the network's default of 1.
    /// </summary>
    [Fact]
    public void ModelsTrainAtTheNormOfTheirPaper()
    {
        var tokens = new NeuralNetworkArchitecture<double>(
            InputType.TwoDimensional, NeuralNetworkTaskType.SequenceClassification, inputHeight: 8, inputWidth: 100, outputSize: 9);
        var frames = new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 3);
        Assert.Equal(5.0, StepNorm(new BiLSTMCRF<double>(tokens)));
        Assert.Equal(5.0, StepNorm(new CNNBiLSTMCRF<double>(tokens)));
        Assert.Equal(5.0, StepNorm(new LSTMCRF<double>(tokens)));
        Assert.Equal(0.0, StepNorm(new BasicVSR<double>(frames)));
        Assert.Equal(0.0, StepNorm(new IFRNet<double>(frames)));
    }

    // The network's clip and the optimizer's both act, so the tighter one holds.
    private static double StepNorm(NeuralNetworkBase<double> network)
    {
        using (network)
        {
            var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
                network.ResolveTrainingOptimizer());
            double[] norms = { network.StepMaxGradNorm(optimizer), optimizer.TapeStepGradientClipNorm };
            return norms.Where(norm => norm > 0.0).DefaultIfEmpty(0.0).Min();
        }
    }

    private static double ShardedNorm(int rank, int processes, string group)
    {
        var backend = new InMemoryCommunicationBackend<double>(rank, processes, group);
        backend.Initialize();
        try
        {
            using var coordinator = new DistributedTapeCoordinator<double>(backend, DistributedStrategy.ZeRO2);
            return AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile: false,
                StreamingTrainingMode.ForceOff, coordinator: coordinator);
        }
        finally
        {
            backend.Shutdown();
        }
    }

    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(actual - expected) <= Tolerance * expected, $"expected norm {expected:R}, applied {actual:R}");

    private static double AppliedNorm(
        string model,
        Action<StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>> configure,
        bool compile, StreamingTrainingMode streaming, double? networkNorm = null, bool attach = false,
        DistributedTapeCoordinator<double>? coordinator = null)
    {
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });

            var options = new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = LearningRate,
                UseAdaptiveLearningRate = false,
            };
            configure(options);
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 12, outputSize: 1);

            bool forecaster = model == "MOMENT";
            var networkOptions = new FeedForwardNeuralNetworkOptions { Seed = 7 };
            if (networkNorm is { } norm) networkOptions.MaxGradNorm = norm;
            using NeuralNetworkBase<double> network = forecaster
                ? new MOMENT<double>(architecture, optimizer: optimizer, options: new MOMENTOptions<double>
                {
                    ContextLength = 12, ForecastHorizon = 1, PatchLength = 4, HiddenDimension = 16, NumLayers = 1,
                    NumHeads = 2, IntermediateSize = 32, DropoutRate = 0.0, NumFeatures = 1, Seed = 7,
                })
                : new FeedForwardNeuralNetwork<double>(architecture, optimizer: optimizer, options: networkOptions);
            network.StreamingTraining = streaming;
            if (attach) optimizer.SetModel(network);

            const int rows = 8;
            var input = new Tensor<double>(forecaster ? new[] { rows, 12, 1 } : new[] { rows, 12 });
            var target = new Tensor<double>(new[] { rows, 1 });
            for (int i = 0; i < input.Length; i++) input.SetFlat(i, 50.0 + 20.0 * Math.Sin(1.7 * i));
            for (int i = 0; i < rows; i++) target.SetFlat(i, 300.0 + 10.0 * i);

            network.Predict(input);
            if (coordinator is not null) network.DistributedCoordinator = coordinator;
            var before = network.GetParameters().ToArray();
            network.Train(input, target);
            var after = network.GetParameters().ToArray();

            double squared = 0.0;
            for (int i = 0; i < before.Length; i++)
                squared += (after[i] - before[i]) * (after[i] - before[i]);
            return Math.Sqrt(squared) / LearningRate;
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }
}
