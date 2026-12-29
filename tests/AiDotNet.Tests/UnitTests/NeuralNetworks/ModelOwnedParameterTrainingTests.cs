using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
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
using AiDotNet.NeuralNetworks.Options;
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
    private const double DefaultNorm = 1.0;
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
            var optimizer = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = LearningRate, UseAdaptiveLearningRate = false,
                    EnableGradientClipping = optimizerNorm > 0, MaxGradientNorm = optimizerNorm > 0 ? optimizerNorm : 1.0,
                });
            // A recipe hands its optimizer to the step, as the text-to-speech models do.
            if (path.Contains("recipe")) network.Recipe = optimizer;
            else network.SetBaseTrainOptimizer(optimizer);
            network.SumsTerms = path.Contains("summed");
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
    /// A custom objective whose recipe supplies the optimizer is clipped as that optimizer says, on every path: the
    /// network's default norm of 1 neither overrides a looser limit nor clips for an optimizer that does not. The step
    /// still reports its norm.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData("outside, recipe, custom, eager", 1.25)]
    [InlineData("outside, recipe, custom, compiled", 1.25)]
    [InlineData("outside, recipe, custom, distributed", 1.25)]
    [InlineData("outside, recipe, custom, summed", 1.25)]
    [InlineData("outside, recipe, custom, eager", 0.0)]
    [InlineData("outside, recipe, custom, compiled", 0.0)]
    [InlineData("outside, recipe, custom, distributed", 0.0)]
    [InlineData("outside, recipe, custom, summed", 0.0)]
    [InlineData("recipe, custom, eager", 0.0)]
    [InlineData("recipe, custom, compiled", 0.0)]
    public async Task ACustomObjectiveWithARecipeOptimizer_IsClippedByThatOptimizerOnly(string path, double recipeNorm)
    {
        await Task.Yield();
        var unclipped = Step(path.StartsWith("outside", StringComparison.Ordinal) ? "outside, custom, eager" : "custom, eager", maxNorm: 1e9);
        double norm = Norm(unclipped) / LearningRate;
        Assert.True(norm > 1.2 * Math.Max(recipeNorm, 1.0), $"The gradient norm {norm:G6} is too small to test the clip.");
        double optimizerNorm = recipeNorm > 0 ? recipeNorm : norm;
        bool reportsNorm = recipeNorm > 0 || !path.EndsWith("compiled", StringComparison.Ordinal);
        Action<SharedParameterNetwork>? inspect = reportsNorm ? AssertReportsNorm : null;

        var clipped = path.EndsWith("distributed", StringComparison.Ordinal)
            ? await DistributedStep(path, DefaultNorm, recipeNorm, inspect) : Step(path, DefaultNorm, recipeNorm, inspect);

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
        await Task.Yield();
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

        public IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>? Recipe { get; set; }

        public bool SumsTerms { get; set; }

        public void TrainOwnObjective(Tensor<float> input, Tensor<float> target)
        {
            if (SumsTerms)
            {
                Tensor<float> Half() => Engine.TensorMultiplyScalar(Objective(input, target), 0.5f);
                TrainWithSummedCustomObjectives(input, target, new Func<Tensor<float>>[] { Half, Half }, Recipe);
            }
            else TrainWithCustomObjective(input, target, Objective, Recipe);
        }

        private Tensor<float> Objective(Tensor<float> x, Tensor<float> y)
            => new MeanSquaredErrorLoss<float>().ComputeTapeLoss(PoisonsGradient ? Poisoned(Run(x)) : Run(x), y);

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

/// <summary>
/// Parameters a model owns outside <c>Layers</c> (a class token, a position table, learned queries) take the configured
/// optimizer's step whether the training step runs eagerly or on a compiled plan. The eager step used to give them plain
/// gradient descent. Every compiled step starts from the weights the eager run had there, so each step is compared on its
/// own while the optimizer's moments carry over.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class ModelOwnedParameterTrainingTests
{
    private const int Steps = 3;

    private sealed record Run<T>(Dictionary<string, double[]>[] Before, Dictionary<string, double[]>[] After, Vector<T>[] Starts, long FusedSteps);

    private static NeuralNetworkBase<T> Build<T>(string model) => model switch
    {
        "VisionTransformer" => new VisionTransformer<T>(
            new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 5) { RandomSeed = 11 },
            options: new VisionTransformerOptions
            {
                ImageHeight = 16,
                ImageWidth = 16,
                InputChannels = 3,
                PatchSize = 8,
                NumClasses = 5,
                HiddenDim = 16,
                NumLayers = 1,
                NumHeads = 2,
                MlpDim = 32,
                Seed = 11
            }),
        "Blip2" => new Blip2NeuralNetwork<T>(
            new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 10) { RandomSeed = 11 },
            options: new Blip2Options
            {
                EmbeddingDimension = 16, MaxSequenceLength = 16, ImageSize = 16, PatchSize = 8, Channels = 3,
                QformerHiddenDim = 32, VisionDim = 32, LmHiddenDim = 32, NumQformerLayers = 1, NumQueryTokens = 4,
                NumHeads = 2, NumLmDecoderLayers = 1, VocabSize = 1000, Seed = 11,
            },
            lossFunction: new MeanSquaredErrorLoss<T>()),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, "No such model."),
    };

    private static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> Optimizer<T>(bool adam) => adam
        ? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 0.01, UseAdaptiveLearningRate = false })
        : new MomentumOptimizer<T, Tensor<T>, Tensor<T>>(null,
            new MomentumOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 0.05, InitialMomentum = 0.9, UseAdaptiveLearningRate = false, UseAdaptiveMomentum = false,
            });

    private static Dictionary<string, double[]> Read<T>(NeuralNetworkBase<T> network, string[] names) => names.ToDictionary(
        name => name,
        name => network.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(network) is Tensor<T> tensor
            ? tensor.ToArray().Select(value => Convert.ToDouble(value)).ToArray()
            : throw new InvalidOperationException($"{network.GetType().Name} has no tensor {name}."));

    private static Tensor<T> Wave<T>(int[] shape, double phase) => new(
        Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b))
            .Select(i => (T)Convert.ChangeType(0.5 + 0.4 * Math.Sin(0.37 * i + phase), typeof(T))).ToArray(), shape);

    private static Run<T> Train<T>(string model, bool adam, bool compile, string[] names, Vector<T>[]? starts)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<T>.Invalidate();
            CompiledTapeTrainingStep<T>.ResetFusedStepCount();
            using var network = Build<T>(model);
            // BLIP-2 encodes one [channels, height, width] image at a time.
            var image = model == "Blip2" ? new[] { 3, 16, 16 } : new[] { 1, 3, 16, 16 };
            // Sizes the lazy layers, so the parameter vector is complete.
            var output = network.Predict(Wave<T>(image, 0));
            // The published Vision Transformer head starts at zero, which passes no gradient back on the first step.
            if (model == "VisionTransformer")
            {
                var head = (DenseLayer<T>)network.Layers[network.Layers.Count - 1];
                head.SetParameters(new Vector<T>(Wave<T>(new[] { (int)head.ParameterCount }, 0.7).ToArray()));
            }
            network.SetBaseTrainOptimizer(Optimizer<T>(adam));
            var before = new Dictionary<string, double[]>[Steps];
            var after = new Dictionary<string, double[]>[Steps];
            var used = new Vector<T>[Steps];
            for (int step = 0; step < Steps; step++)
            {
                if (starts is not null) network.SetParameters(starts[step]);
                used[step] = network.GetParameters();
                before[step] = Read(network, names);
                var target = model == "Blip2" ? Wave<T>(output.Shape.ToArray(), 1.0 + step) : new Tensor<T>(output.Shape.ToArray());
                if (model != "Blip2") target[step] = (T)Convert.ChangeType(1.0, typeof(T));
                network.Train(Wave<T>(image, step), target);
                after[step] = Read(network, names);
            }
            return new Run<T>(before, after, used, CompiledTapeTrainingStep<T>.GetFusedStepCount());
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<T>.Invalidate();
        }
    }

    private static void AssertSameUpdates<T>(string model, bool adam, string[] names, double tolerance, double rounding)
    {
        var eager = Train<T>(model, adam, compile: false, names, null);
        var compiled = Train(model, adam, compile: true, names, eager.Starts);
        Assert.Equal(0, eager.FusedSteps);
        Assert.Equal(Steps, compiled.FusedSteps);
        for (int step = 0; step < Steps; step++)
            foreach (string name in names)
            {
                double[] from = eager.Before[step][name], e = eager.After[step][name], c = compiled.After[step][name];
                Assert.Equal(from, compiled.Before[step][name]);
                double scale = from.Zip(e, (a, b) => Math.Abs(b - a)).Max();
                double worst = e.Zip(c, (a, b) => Math.Abs(b - a)).Max();
                Assert.True(scale > 0, $"{model} {name} step {step} did not move.");
                double allowed = tolerance * scale + rounding * from.Max(value => Math.Abs(value));
                Assert.True(worst <= allowed, $"{model} {name} step {step}: compiled and eager differ by {worst:G6}, allowed {allowed:G6} (update {scale:G6}).");
            }
    }

    [Theory(Timeout = 120000)]
    [InlineData("VisionTransformer", "_clsToken,_positionalEmbeddings")]
    [InlineData("Blip2", "_queryTokens,_queryPositionalEmbeddings,_visionClsToken,_visionPositionalEmbeddings")]
    public async Task Adam_StepsModelOwnedParametersAlikeEagerAndCompiled(string model, string parameters)
    {
        await Task.Yield();
        AssertSameUpdates<double>(model, adam: true, parameters.Split(','), tolerance: 1e-5, rounding: 0);
    }

    // In float: AiDotNet.Tensors 0.156.0 has no compiled momentum kernel for double. The rounding term covers storing a
    // float parameter.
    [Theory(Timeout = 120000)]
    [InlineData("VisionTransformer", "_clsToken,_positionalEmbeddings")]
    [InlineData("Blip2", "_queryTokens,_queryPositionalEmbeddings,_visionClsToken,_visionPositionalEmbeddings")]
    public async Task Momentum_StepsModelOwnedParametersAlikeEagerAndCompiled(string model, string parameters)
    {
        await Task.Yield();
        AssertSameUpdates<float>(model, adam: false, parameters.Split(','), tolerance: 1e-3, rounding: 2.4e-7);
    }
}
