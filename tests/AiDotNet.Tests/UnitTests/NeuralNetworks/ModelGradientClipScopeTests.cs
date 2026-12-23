using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Attributes;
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

    /// <summary>The change one training step makes to every distinct trained parameter.</summary>
    private static double[][] Step(string path, double maxNorm)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = path == "compiled" });
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            using var network = new SharedParameterNetwork(maxNorm);
            network.SetBaseTrainOptimizer(new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = LearningRate, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
                }));
            network.StreamingTraining = path.StartsWith("streaming", StringComparison.Ordinal)
                ? StreamingTrainingMode.ForceOn : StreamingTrainingMode.ForceOff;
            if (path == "streaming, two passes") network.StreamingGradientClipMode = StreamingGradientClipMode.ExactTwoPassCheckpointed;

            Tensor<float> input = Wave(3, 0.5, 0.2), target = Wave(3, 1.0, 1.1, shift: -4.0);
            var parameters = network.Trained;
            var before = parameters.Select(p => p.ToArray()).ToArray();
            network.SetTrainingMode(true);
            if (path == "accumulated")
                network.TrainWithTapeAccumulated(new[]
                {
                    (RowsOf(input, 0, Rows / 2), RowsOf(target, 0, Rows / 2)),
                    (RowsOf(input, Rows / 2, Rows / 2), RowsOf(target, Rows / 2, Rows / 2)),
                });
            else
                network.Train(input, target);

            Assert.Equal(path == "compiled" ? 1 : 0, CompiledTapeTrainingStep<float>.GetFusedStepCount());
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
    public async Task OneClippedStep_ScalesEveryTrainedParameterByOneNorm(string path)
    {
        await Task.Yield();
        var unclipped = Step("eager", maxNorm: 1e9);
        double norm = Norm(unclipped) / LearningRate;
        Assert.True(norm > 4 * MaxNorm, $"The gradient norm {norm:G6} is too small to test the clip.");
        // Leaving out any one parameter, or counting it twice, must be visible in the norm.
        Assert.All(unclipped, update => Assert.True(Norm(new[] { update }) / LearningRate > 0.25 * norm));

        var clipped = Step(path, MaxNorm);

        Assert.Equal(MaxNorm, Norm(clipped) / LearningRate, 4);
        for (int p = 0; p < clipped.Length; p++)
            for (int i = 0; i < clipped[p].Length; i++)
                Assert.Equal(unclipped[p][i] * MaxNorm / norm, clipped[p][i], 5);
    }

    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
    private sealed class SharedParameterNetwork : NeuralNetworkBase<float>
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
}
