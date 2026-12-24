using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The model's gradient clip is one norm over every trained parameter, each counted once, on every training path: what
/// torch's <c>clip_grad_norm_(model.parameters())</c> does. The model keeps parameters outside <c>Layers</c>, uses one
/// layer and one tensor twice, and declares both twice. Under plain gradient descent the update is the learning rate
/// times the clipped gradient, so its norm shows a parameter that was left out, counted twice or scaled twice.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class ModelGradientClipScopeTests
{
    private const double MaxNorm = 0.5;
    private const double LearningRate = 0.25;
    private const int Rows = 4;

    private static Tensor<float> Wave(int columns, double scale, double phase, double shift = 0) => new(
        Enumerable.Range(0, Rows * columns).Select(i => (float)(shift + scale * Math.Sin(0.9 * i + phase))).ToArray(), new[] { Rows, columns });

    private static Tensor<float> RowsOf(Tensor<float> batch, int from, int count) => new(
        batch.ToArray().Skip(from * batch.Shape[1]).Take(count * batch.Shape[1]).ToArray(), new[] { count, batch.Shape[1] });

    /// <summary>One training step split over two ranks, each with half the rows; both must end at the same weights.</summary>
    private static async Task<double[][]> DistributedStep(string path, double maxNorm, double optimizerNorm = 0,
        Action<SharedParameterNetwork>? inspect = null)
    {
        string session = Guid.NewGuid().ToString("N");
        var ranks = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
        {
            var backend = new InMemoryCommunicationBackend<float>(rank, 2, session);
            backend.Initialize();
            try
            {
                using var coordinator = new DistributedTapeCoordinator<float>(backend, DistributedStrategy.DDP);
                return Step(path, maxNorm, optimizerNorm, inspect, coordinator, rank);
            }
            finally
            {
                backend.Shutdown();
            }
        })));
        for (int p = 0; p < ranks[0].Length; p++)
            Assert.Equal(ranks[0][p], ranks[1][p]);
        return ranks[0];
    }

    /// <summary>The change one training step makes to every distinct trained parameter.</summary>
    private static double[][] Step(string path, double maxNorm, double optimizerNorm = 0,
        Action<SharedParameterNetwork>? inspect = null, DistributedTapeCoordinator<float>? coordinator = null, int rank = 0)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = path.EndsWith("compiled", StringComparison.Ordinal) });
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            using var network = path.StartsWith("outside", StringComparison.Ordinal)
                ? new OutsideParameterNetwork(maxNorm) : new SharedParameterNetwork(maxNorm);
            network.SetBaseTrainOptimizer(new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = LearningRate, UseAdaptiveLearningRate = false,
                    EnableGradientClipping = optimizerNorm > 0, MaxGradientNorm = optimizerNorm > 0 ? optimizerNorm : 1.0,
                }));
            network.StreamingTraining = path.StartsWith("streaming", StringComparison.Ordinal)
                ? StreamingTrainingMode.ForceOn : StreamingTrainingMode.ForceOff;
            if (path == "streaming, two passes") network.StreamingGradientClipMode = StreamingGradientClipMode.ExactTwoPassCheckpointed;

            Tensor<float> input = Wave(3, 0.5, 0.2), target = Wave(3, 1.0, 1.1, shift: -4.0);
            if (coordinator is not null)
            {
                input = RowsOf(input, rank * Rows / 2, Rows / 2);
                target = RowsOf(target, rank * Rows / 2, Rows / 2);
                network.DistributedCoordinator = coordinator;
            }
            network.PoisonsGradient = path.Contains("NaN");
            var parameters = network.Trained;
            var before = parameters.Select(p => p.ToArray()).ToArray();
            network.SetTrainingMode(true);
            if (path == "accumulated")
                network.TrainWithTapeAccumulated(new[]
                {
                    (RowsOf(input, 0, Rows / 2), RowsOf(target, 0, Rows / 2)),
                    (RowsOf(input, Rows / 2, Rows / 2), RowsOf(target, Rows / 2, Rows / 2)),
                });
            else if (path.Contains("custom"))
                network.TrainOwnObjective(input, target);
            else
                network.Train(input, target);
            network.DistributedCoordinator = null;
            inspect?.Invoke(network);

            Assert.Equal(path.EndsWith("compiled", StringComparison.Ordinal) ? 1 : 0, CompiledTapeTrainingStep<float>.GetFusedStepCount());
            if (path == "streaming, staged") Assert.Equal(StreamingGradientClipMode.ExactStagedGlobalNorm, network.LastSelectedStreamingClipMode);
            if (path == "streaming, two passes") Assert.Equal(StreamingGradientClipMode.ExactTwoPassCheckpointed, network.LastSelectedStreamingClipMode);
            return parameters.Select((p, i) => p.ToArray().Zip(before[i], (after, from) => (double)after - from).ToArray()).ToArray();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<float>.Invalidate();
        }
    }

    private static double Norm(IEnumerable<double[]> values) => Math.Sqrt(values.Sum(v => v.Sum(x => x * x)));

    [Theory(Timeout = 60000)]
    [InlineData("eager")]
    [InlineData("compiled")]
    [InlineData("accumulated")]
    [InlineData("streaming, staged")]
    [InlineData("streaming, two passes")]
    [InlineData("distributed")]
    [InlineData("streaming, distributed")]
    [InlineData("custom, eager")]
    [InlineData("custom, compiled")]
    [InlineData("custom, distributed")]
    public async Task OneClippedStep_ScalesEveryTrainedParameterByOneNorm(string path)
    {
        await Task.Yield();
        var unclipped = Step("eager", maxNorm: 1e9);
        double norm = Norm(unclipped) / LearningRate;
        Assert.True(norm > 4 * MaxNorm, $"The gradient norm {norm:G6} is too small to test the clip.");
        // Leaving out any one parameter, or counting it twice, must be visible in the norm.
        Assert.All(unclipped, update => Assert.True(Norm(new[] { update }) / LearningRate > 0.25 * norm));

        var clipped = path.EndsWith("distributed", StringComparison.Ordinal)
            ? await DistributedStep(path, MaxNorm) : Step(path, MaxNorm);

        Assert.Equal(MaxNorm, Norm(clipped) / LearningRate, 4);
        for (int p = 0; p < clipped.Length; p++)
            for (int i = 0; i < clipped[p].Length; i++)
                Assert.Equal(unclipped[p][i] * MaxNorm / norm, clipped[p][i], 5);
    }

    /// <summary>
    /// A custom objective that trains nothing in <c>Layers</c> is clipped by its optimizer alone, on every path: the
    /// model's tighter limit does not override the one its recipe gives the optimizer. The step still reports its norm.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData("outside, custom, eager")]
    [InlineData("outside, custom, compiled")]
    [InlineData("outside, custom, distributed")]
    public async Task ACustomObjectiveWithoutTrainedLayers_IsClippedByItsOptimizerOnly(string path)
    {
        await Task.Yield();
        const double optimizerNorm = 2 * MaxNorm;
        var unclipped = Step("outside, custom, eager", maxNorm: 1e9);
        double norm = Norm(unclipped) / LearningRate;
        Assert.True(norm > 2 * optimizerNorm, $"The gradient norm {norm:G6} is too small to test the clip.");

        var clipped = path.EndsWith("distributed", StringComparison.Ordinal)
            ? await DistributedStep(path, MaxNorm, optimizerNorm, AssertReportsNorm) : Step(path, MaxNorm, optimizerNorm, AssertReportsNorm);

        void AssertReportsNorm(SharedParameterNetwork network)
        {
            long planSteps = 0;
            double? reported = path.EndsWith("compiled", StringComparison.Ordinal)
                ? CompiledTapeTrainingStep<float>.TryReadPlanGradientNorm(network, ref planSteps, allowDeviceRead: true)
                : network.TryGetLastGradientNorm(allowDeviceRead: true);
            Assert.Equal(norm, reported ?? double.NaN, 3);
            Assert.False(network.LastStepHadNonFiniteGradients);
        }

        Assert.Equal(optimizerNorm, Norm(clipped) / LearningRate, 4);
        for (int p = 0; p < clipped.Length; p++)
            for (int i = 0; i < clipped[p].Length; i++)
                Assert.Equal(unclipped[p][i] * optimizerNorm / norm, clipped[p][i], 5);
    }

    /// <summary>A finite loss with a NaN gradient is reported, with and without trained parameters in <c>Layers</c>.</summary>
    [Theory(Timeout = 60000)]
    [InlineData("custom, NaN, eager")]
    [InlineData("outside, custom, NaN, eager")]
    [InlineData("outside, custom, NaN, distributed")]
    public async Task ACustomObjectiveWithANaNGradient_IsReported(string path)
    {
        int inspected = 0;
        void AssertReported(SharedParameterNetwork network)
        {
            Assert.True(network.LastStepHadNonFiniteGradients);
            System.Threading.Interlocked.Increment(ref inspected);
        }

        if (path.EndsWith("distributed", StringComparison.Ordinal)) await DistributedStep(path, MaxNorm, inspect: AssertReported);
        else Step(path, MaxNorm, inspect: AssertReported);
        Assert.True(inspected > 0);
    }

    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
    private class SharedParameterNetwork : NeuralNetworkBase<float>
    {
        private readonly double _maxNorm;
        private readonly DenseLayer<float> _shared = new(3);
        private readonly DenseLayer<float> _head = new(3);
        private readonly Tensor<float> _offset = new(new[] { 0.7f, -0.4f, 0.9f }, new[] { 1, 3 });

        public SharedParameterNetwork(double maxNorm)
            : base(new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 3, outputSize: 3) { RandomSeed = 5 }, new MeanSquaredErrorLoss<float>(), maxNorm)
        {
            _maxNorm = maxNorm;
            Layers.Add(_shared);
            var sample = new Tensor<float>(new[] { 1, 3 });
            _ = _shared.Forward(sample);
            _ = _head.Forward(sample);
            Fill(_shared, 0.3);
            Fill(_head, 1.7);
        }

        private static void Fill(DenseLayer<float> layer, double phase) => layer.SetParameters(new Vector<float>(
            Enumerable.Range(0, (int)layer.ParameterCount).Select(i => (float)Math.Sin(1.3 * i + phase)).ToArray()));

        public IReadOnlyList<Tensor<float>> Trained => _shared.GetTrainableParameters()
            .Concat(_head.GetTrainableParameters()).Append(_offset).ToList();

        protected override IEnumerable<LayerBase<float>?> GetExtraTrainableLayers()
        {
            yield return _head;
            yield return _shared;
            yield return _head;
        }

        protected override IEnumerable<Tensor<float>> GetExtraTrainableTensors()
        {
            yield return _offset;
            yield return _offset;
        }

        protected IReadOnlyList<Tensor<float>> Outside => _head.GetTrainableParameters().Append(_offset).ToList();

        public void TrainOwnObjective(Tensor<float> input, Tensor<float> target) => TrainWithCustomObjective(
            input, target, (x, y) => new MeanSquaredErrorLoss<float>().ComputeTapeLoss(PoisonsGradient ? Poisoned(Run(x)) : Run(x), y));

        public bool PoisonsGradient { get; set; }

        // Adds offset * 0 * 1e30 * 1e30: zero going forward, while going back 1e30 * 1e30 is infinite and times 0 is NaN.
        private Tensor<float> Poisoned(Tensor<float> output)
        {
            var zero = Engine.TensorMultiplyScalar(_offset, 0f);
            return Engine.TensorAdd(output, Engine.TensorMultiplyScalar(Engine.TensorMultiplyScalar(zero, 1e30f), 1e30f));
        }

        private Tensor<float> Run(Tensor<float> input)
        {
            var once = Engine.TensorAdd(_shared.Forward(input), _offset);
            return _head.Forward(Engine.TensorAdd(_shared.Forward(once), _offset));
        }

        protected override Tensor<float> PredictCore(Tensor<float> input) => Run(input);

        public override Tensor<float> ForwardForTraining(Tensor<float> input) => Run(input);

        protected override void InitializeLayers()
        {
        }

        public override ModelMetadata<float> GetModelMetadata() => new() { Name = nameof(SharedParameterNetwork) };

        protected override void SerializeNetworkSpecificData(BinaryWriter writer)
        {
        }

        protected override void DeserializeNetworkSpecificData(BinaryReader reader)
        {
        }

        protected override IFullModel<float, Tensor<float>, Tensor<float>> CreateNewInstance() => new SharedParameterNetwork(_maxNorm);
    }

    /// <summary>The same model with its one entry of <c>Layers</c> frozen, trained through an objective of its own.</summary>
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
    private sealed class OutsideParameterNetwork : SharedParameterNetwork
    {
        private readonly double _norm;

        public OutsideParameterNetwork(double maxNorm) : base(maxNorm) => _norm = maxNorm;

        protected override IReadOnlyList<Tensor<float>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<float>> parameters)
            => parameters.Where(p => Outside.Any(o => ReferenceEquals(o, p))).ToList();

        protected override IFullModel<float, Tensor<float>, Tensor<float>> CreateNewInstance() => new OutsideParameterNetwork(_norm);
    }
}
