using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A compiled training step replays a recorded graph, so everything a loss reads from the batch has to be read again on
/// every replay. A label, mask or index the recording copied to the host stays the first batch's for the whole run:
/// nothing fails, and the model trains on the wrong targets. Every loss of the library therefore trains here on three
/// different batches, compiled and uncompiled, and must end with the same weights. The losses are found by reflection, so
/// a new one is covered without being named.
/// </summary>
public sealed class CompiledStepsFollowTheirBatchTests
{
    private const int Rows = 6, Features = 5, Outputs = 4, Batches = 3;

    /// <summary>How a batch's targets are laid out for an output of [rows, outputs].</summary>
    public enum Layout { Values, Distribution, OneHot, Signs, ClassIndex, ClassIndexSomeIgnored, Boxes }

    public static IEnumerable<object[]> Losses()
        => LossTypes().Select(type => new object[] { type.FullName ?? type.Name });

    private static IEnumerable<Type> LossTypes()
        => typeof(LossFunctionBase<>).Assembly.GetTypes()
            .Where(type => type is { IsClass: true, IsAbstract: false, IsNested: false, IsGenericTypeDefinition: true }
                && type.GetGenericArguments().Length == 1 && DerivesFromLossBase(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal);

    private static bool DerivesFromLossBase(Type type)
    {
        for (var b = type.BaseType; b is not null; b = b.BaseType)
            if (b.IsGenericType && b.GetGenericTypeDefinition() == typeof(LossFunctionBase<>)) return true;
        return false;
    }

    // Losses whose step needs an input this test does not build yet: images, spectra, padded sequences, or a network of
    // their own. A loss missing here and not trainable below fails the test, and so does one listed without need.
    private static readonly HashSet<string> NeedsItsOwnInputs = new(StringComparer.Ordinal)
    {
        "APNet2GeneratorLoss`1", "AdversarialLoss`1", "CTCLoss`1", "DistillationLossAdapter`1", "FactorVAEObjective`1",
        "FlowLoss`1", "IgnoreIndexCrossEntropyLoss`1", "NnUNetDiceCrossEntropyLoss`1",
        "NoiseContrastiveEstimationLoss`1", "OpenVocabularyPaperLoss`1", "ParaformerObjective`1", "PerceptualLoss`1",
        "SwinUNETRDiceCrossEntropyLoss`1", "TransUNetDiceCrossEntropyLoss`1", "UniverSegSoftDiceLoss`1",
    };

    // Their gradient does not contain the targets: the mean of (target - output), and a loss of the outputs alone.
    private static readonly HashSet<string> GradientIgnoresTargets = new(StringComparer.Ordinal)
    {
        "MeanBiasErrorLoss`1", "TripletLoss`1",
    };

    [Theory]
    [MemberData(nameof(Losses))]
    public void CompiledSteps_TrainOnEachBatchsOwnTargets(string lossName)
    {
        var type = LossTypes().Single(t => t.FullName == lossName).MakeGenericType(typeof(double));
        bool ran = false, readsTargets = false;
        var refusals = new List<string>();
        foreach (Layout layout in Enum.GetValues(typeof(Layout)))
        {
            foreach (bool accumulated in new[] { false, true })
            {
                double[] eager, stale;
                try
                {
                    eager = Train(CreateLoss(type), layout, compiled: false, accumulated, repeatFirstTargets: false);
                    stale = Train(CreateLoss(type), layout, compiled: false, accumulated, repeatFirstTargets: true);
                }
                catch (Exception refusal) when (refusal is not OutOfMemoryException)
                {
                    // This loss does not take targets of this layout.
                    refusals.Add($"{layout}: {refusal.GetType().Name} {refusal.Message}");
                    continue;
                }

                if (eager.Any(v => double.IsNaN(v) || double.IsInfinity(v)))
                {
                    refusals.Add($"{layout}: the uncompiled step is not finite");
                    continue;
                }

                ran = true;
                double tolerance = 1e-9 * Math.Max(1.0, eager.Max(Math.Abs));
                readsTargets |= Largest(eager, stale) > tolerance;
                var compiled = Train(CreateLoss(type), layout, compiled: true, accumulated, repeatFirstTargets: false);
                double difference = Largest(eager, compiled);
                Assert.True(difference <= tolerance,
                    $"{type.Name} with {layout} targets, {(accumulated ? "accumulated" : "ordinary")} steps: the compiled weights "
                    + $"differ from the uncompiled ones by {difference:G3} (training on the first batch's targets throughout "
                    + $"would give {Largest(compiled, stale):G3} from here)");
            }
        }

        Assert.True(ran != NeedsItsOwnInputs.Contains(type.Name), ran
            ? $"{type.Name} is checked here; take it off the list of losses that are not."
            : $"{type.Name} trained with none of the target layouts, so nothing checked it: " + string.Join("; ", refusals));
        // Only a step that depends on the targets can show a stale one.
        Assert.Equal(ran && !GradientIgnoresTargets.Contains(type.Name), readsTargets);
    }

    [Fact]
    public void ClassIndexLabels_TrainThroughARecordedPlan()
    {
        // Falling back to the uncompiled step would pass the comparison above without checking a replay.
        var network = Network(new CrossEntropyWithLogitsLoss<double>(), compiled: true);
        var batches = Enumerable.Range(0, Batches).Select(b => (Input(b), Target(Layout.ClassIndex, b))).ToList();
        network.Predict(batches[0].Item1);
        network.TrainWithTapeAccumulated(batches);
        Assert.Null(network.LastCompiledAccumulationMiss);
        Assert.Equal(Batches, network.CompiledAccumulationMicroBatches);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void TiedReadout_TrainsOnEachBatchsOwnLabels(bool accumulated, bool ignoreSome)
    {
        double[] Run(bool compiled, bool repeatFirst)
        {
            var embedding = new EmbeddingLayer<double>(Outputs, Features);
            var network = Network(new CrossEntropyWithLogitsLoss<double>(), compiled, embedding,
                new DenseLayer<double>(Features, activationFunction: new TanhActivation<double>()),
                new TiedEmbeddingHeadLayer<double>(embedding));
            var layout = ignoreSome ? Layout.ClassIndexSomeIgnored : Layout.ClassIndex;
            var batches = Enumerable.Range(0, Batches)
                .Select(b => (Target(Layout.ClassIndex, b + 1), Target(layout, repeatFirst ? 0 : b))).ToList();
            network.Predict(batches[0].Item1);
            if (accumulated) network.TrainWithTapeAccumulated(batches);
            else foreach (var (input, target) in batches) network.Train(input, target);
            return network.GetParameters().ToArray();
        }

        double[] eager = Run(compiled: false, repeatFirst: false), compiled = Run(compiled: true, repeatFirst: false);
        Assert.True(Largest(eager, Run(compiled: false, repeatFirst: true)) > 1e-6, "the step does not depend on the labels");
        Assert.True(Largest(eager, compiled) < 1e-9, $"compiled and uncompiled weights differ by {Largest(eager, compiled):G3}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void IgnoredLabels_WeighMicroBatchesByTheirSupervisedRows(bool compiled)
    {
        double[] Run(bool accumulated)
        {
            var network = Network(new CrossEntropyWithLogitsLoss<double>(), compiled);
            var parts = Enumerable.Range(0, 2).Select(b => (Input(b),
                Fill(new[] { Rows }, r => b == 0 && r > 0 ? -1 : (r + b) % Outputs))).ToList();
            network.Predict(parts[0].Item1);
            if (accumulated) network.TrainWithTapeAccumulated(parts);
            else network.Train(
                Fill(new[] { 2 * Rows, Features }, i => parts[i / (Rows * Features)].Item1[i % (Rows * Features)]),
                Fill(new[] { 2 * Rows }, r => parts[r / Rows].Item2[r % Rows]));
            return network.GetParameters().ToArray();
        }

        Assert.True(Largest(Run(accumulated: false), Run(accumulated: true)) < 1e-9);
    }

    private static double Largest(double[] a, double[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    private static LossFunctionBase<double> CreateLoss(Type type)
    {
        var constructor = type.GetConstructors(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .OrderBy(c => c.GetParameters().Count(p => !p.IsOptional)).ThenBy(c => c.GetParameters().Length).First();
        var arguments = constructor.GetParameters()
            .Select(p => p.IsOptional ? (p.DefaultValue is DBNull ? null : p.DefaultValue) : Argument(type, p)).ToArray();
        return (LossFunctionBase<double>)constructor.Invoke(arguments);
    }

    private static object Argument(Type loss, ParameterInfo parameter)
    {
        var wanted = parameter.ParameterType;
        if (wanted == typeof(int)) return Outputs;
        if (wanted == typeof(double)) return 0.5;
        if (wanted == typeof(bool)) return true;
        if (wanted == typeof(bool[])) return Enumerable.Range(0, Rows).Select(i => i % 3 != 1).ToArray();
        if (wanted == typeof(Vector<double>)) return new Vector<double>(Enumerable.Repeat(1.0, Outputs).ToArray());
        if (wanted == typeof((LossFunctionBase<double>, double)[]))
            return new (LossFunctionBase<double>, double)[] { (new MeanSquaredErrorLoss<double>(), 0.5), (new BinaryCrossEntropyLoss<double>(), 0.5) };
        if (wanted.IsAssignableFrom(typeof(MeanSquaredErrorLoss<double>))) return new MeanSquaredErrorLoss<double>();
        throw new InvalidOperationException(
            $"{loss.Name} needs a {wanted} ({parameter.Name}); add how to make one here so that its compiled steps are checked.");
    }

    private static double[] Train(LossFunctionBase<double> loss, Layout layout, bool compiled, bool accumulated, bool repeatFirstTargets)
    {
        var network = Network(loss, compiled);
        var batches = Enumerable.Range(0, Batches)
            .Select(b => (Input: Input(b), Target: Target(layout, repeatFirstTargets ? 0 : b))).ToList();
        network.Predict(batches[0].Input);
        if (accumulated) network.TrainWithTapeAccumulated(batches);
        else foreach (var (input, target) in batches) network.Train(input, target);
        return network.GetParameters().ToArray();
    }

    private static Tensor<double> Input(int batch)
        => Fill(new[] { Rows, Features }, i => Math.Sin(1.7 * (i + batch * Rows * Features) + 0.3));

    private static Tensor<double> Target(Layout layout, int batch)
    {
        int Class(int row) => (row * row + 2 * batch + batch * row) % Outputs;
        double Value(int i) => 0.5 + 0.45 * Math.Sin(2.3 * i + 1.1 * batch + 0.7);
        switch (layout)
        {
            case Layout.ClassIndex:
                return Fill(new[] { Rows }, r => Class(r));
            case Layout.ClassIndexSomeIgnored:
                return Fill(new[] { Rows }, r => (r + batch) % 4 == 0 ? -1 : Class(r));
            case Layout.OneHot:
                return Fill(new[] { Rows, Outputs }, i => Class(i / Outputs) == i % Outputs ? 1 : 0);
            case Layout.Signs:
                return Fill(new[] { Rows, Outputs }, i => Class(i / Outputs) == i % Outputs ? 1 : -1);
            case Layout.Distribution:
                return Fill(new[] { Rows, Outputs }, i =>
                    Value(i) / Enumerable.Range(i / Outputs * Outputs, Outputs).Sum(Value));
            case Layout.Boxes:
                return Fill(new[] { Rows, Outputs }, i => (i % Outputs < 2 ? 0 : 1) + 0.4 * Value(i));
            default:
                return Fill(new[] { Rows, Outputs }, Value);
        }
    }

    private static Tensor<double> Fill(int[] shape, Func<int, double> value)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = value(i);
        return tensor;
    }

    private static Probe Network(LossFunctionBase<double> loss, bool compiled, params ILayer<double>[] layers)
    {
        var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.05,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });
        var chain = layers.Length > 0 ? layers.ToList() : new List<ILayer<double>>
        {
            new InputLayer<double>(Features),
            new DenseLayer<double>(7, activationFunction: new TanhActivation<double>()),
            new DenseLayer<double>(Outputs, activationFunction: new IdentityActivation<double>()),
        };
        var network = new Probe(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: layers.Length > 0 ? Rows : Features, outputSize: Outputs, layers: chain), optimizer, loss, compiled);
        network.SetBaseTrainOptimizer(optimizer);
        return network;
    }

    private sealed class Probe : FeedForwardNeuralNetwork<double>
    {
        private readonly bool _compiled;

        public Probe(NeuralNetworkArchitecture<double> architecture,
            StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> optimizer,
            LossFunctionBase<double> loss, bool compiled)
            : base(architecture, optimizer: optimizer, lossFunction: loss,
                options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = 1e9, Seed = 17 })
            => _compiled = compiled;

        protected override bool SupportsFusedCompiledTraining => _compiled;
    }
}
