using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNetTests.IntegrationTests.NeuralNetworks;

/// <summary>
/// A training forward that reads one of the step's traced values on the host and builds a tensor from the numbers (here
/// the batch mean of a layer's output, as a per-batch normalization does) used to keep the first batch's number in the
/// compiled plan: every later step subtracted the first batch's mean. The compiled step now refuses such a trace (the
/// graph break <c>torch.compile</c> takes at <c>.item()</c>) and trains eagerly, with the reason recorded, so the loss
/// and the update of every batch are the uncompiled ones. A network without the read still trains compiled.
/// </summary>
[Collection("FusedTrainingSerial")]
public class CompiledStepHostReadTests
{
    private const int Steps = 3;

    /// <summary>Subtracts the batch mean of its input, read on the host: a per-batch statistic built from numbers.</summary>
    private sealed class HostMeanCenteringLayer : ActivationLayer<double>
    {
        internal HostMeanCenteringLayer() : base((IActivationFunction<double>)new IdentityActivation<double>()) { }

        internal bool Reads { get; set; } = true;

        /// <summary>When set, only a batch of this many rows is read on the host.</summary>
        internal int? OnlyRows { get; set; }

        internal int Forwards { get; private set; }

        protected override Tensor<double> ForwardTraced(Tensor<double> input)
        {
            Forwards++;
            var x = base.ForwardTraced(input);
            if (!Reads || (OnlyRows is { } rows && x.Shape[0] != rows)) return x;
            double mean = x.ToArray().Average();
            return Engine.TensorAddScalar(x, -mean);
        }
    }

    private sealed class Network : FeedForwardNeuralNetwork<double>
    {
        internal Network(bool readsOnHost, bool drawsAndCounts = false, bool fused = true,
            IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null) : base(
            new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 6, outputSize: 2)
            {
                RandomSeed = 42
            },
            optimizer ?? (fused ? FixedSgd() : Muon()), new MeanSquaredErrorLoss<double>())
        {
            if (drawsAndCounts)
            {
                Layers.Insert(1, new BatchNormalizationLayer<double>());
                Layers.Insert(2, new DropoutLayer<double>(0.4));
            }

            if (readsOnHost) Layers.Add(new HostMeanCenteringLayer());
        }
    }

    private static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> FixedSgd()
        => new(null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 0.01,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });

    // No fused kernel, so its compiled step computes the gradients only.
    private static MuonOptimizer<double, Tensor<double>, Tensor<double>> Muon()
        => new(null, new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 0.01,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });

    // Batch k is the first batch scaled and shifted, so its mean differs from the first batch's.
    private static Tensor<double> Batch(int step, int width, int rows = 4)
    {
        var values = new double[rows * width];
        for (int i = 0; i < values.Length; i++)
            values[i] = (Math.Sin(0.7 * i + 0.3) + 0.1 * i / values.Length) * (1 + 2 * step) + 5 * step;
        return new Tensor<double>(new[] { rows, width }, new Vector<double>(values));
    }

    private sealed record Run(double[] Start, double[] Losses, double[][] Parameters, long FusedSteps, string Miss, double[] Statistics);

    private static Run Train(bool readsOnHost, bool compile, bool drawsAndCounts = false, bool fused = true, bool sized = true)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            using var network = new Network(readsOnHost, drawsAndCounts, fused);
            if (sized) network.Predict(Batch(0, 6));
            var start = sized ? network.GetParameters().ToArray() : Array.Empty<double>();
            var losses = new double[Steps];
            var parameters = new double[Steps][];
            for (int step = 0; step < Steps; step++)
            {
                network.Train(Batch(step, 6), Batch(step + 7, 2));
                losses[step] = network.GetLastLoss();
                parameters[step] = network.GetParameters().ToArray();
            }

            string miss = network.LastFusedGateMissReason ?? network.FusedSession.LastMissReason ?? "none recorded";
            return new Run(start, losses, parameters, CompiledTapeTrainingStep<double>.GetFusedStepCount(), miss, Statistics(network));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    private static double[] Statistics(Network network) => network.Layers.OfType<BatchNormalizationLayer<double>>()
        .SelectMany(layer => layer.GetRegisteredBuffers()).SelectMany(buffer => buffer.Item2.ToArray()).ToArray();

    private static void RequireSameTraining(Run eager, Run compiled)
    {
        Assert.Equal(eager.Start, compiled.Start);
        for (int step = 0; step < Steps; step++)
        {
            double lossScale = Math.Max(1.0, Math.Abs(eager.Losses[step]));
            Assert.True(Math.Abs(compiled.Losses[step] - eager.Losses[step]) <= 1e-9 * lossScale,
                $"Step {step + 1}: compiled loss {compiled.Losses[step]:R}, uncompiled {eager.Losses[step]:R}. Miss: {compiled.Miss}");
            double[] from = step == 0 ? eager.Start : eager.Parameters[step - 1];
            double[] compiledFrom = step == 0 ? compiled.Start : compiled.Parameters[step - 1];
            double scale = 0, worst = 0;
            for (int i = 0; i < from.Length; i++)
            {
                double update = eager.Parameters[step][i] - from[i];
                scale = Math.Max(scale, Math.Abs(update));
                worst = Math.Max(worst, Math.Abs(compiled.Parameters[step][i] - compiledFrom[i] - update));
            }
            Assert.True(scale > 0, $"Step {step + 1} did not move the weights.");
            Assert.True(worst <= 1e-6 * scale,
                $"Step {step + 1}: the compiled update differs from the uncompiled one by {worst:G6} (largest update {scale:G6}).");
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task HostReadOfATracedValue_TrainsEachBatchOnItsOwnValue()
    {
        await System.Threading.Tasks.Task.Yield();
        var eager = Train(readsOnHost: true, compile: false);
        var compiled = Train(readsOnHost: true, compile: true);

        Assert.Equal(0, eager.FusedSteps);
        RequireSameTraining(eager, compiled);
        // The step did not switch itself off silently: the compiled path says why it trained eagerly.
        Assert.Equal(0, compiled.FusedSteps);
        Assert.Contains("on the host while the compiled plan was traced", compiled.Miss);
    }

    /// <summary>
    /// A refused trace has drawn a dropout mask and updated the running statistics. The eager step that then trains the
    /// batch took the next mask and counted the batch a second time.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task ARefusedTrace_LeavesItsDrawsAndStatisticsToTheEagerStep(bool fused)
    {
        await System.Threading.Tasks.Task.Yield();
        var eager = Train(readsOnHost: true, compile: false, drawsAndCounts: true, fused);
        var compiled = Train(readsOnHost: true, compile: true, drawsAndCounts: true, fused);

        Assert.Contains("on the host while the compiled plan was traced", compiled.Miss);
        RequireSameTraining(eager, compiled);
        Assert.NotEmpty(eager.Statistics);
        for (int i = 0; i < eager.Statistics.Length; i++) Assert.Equal(eager.Statistics[i], compiled.Statistics[i], 9);
    }

    /// <summary>
    /// Without a prediction before it, the first step sizes the lazy layers. The running statistics this creates were not
    /// put back after a refused trace.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task ARefusedFirstStep_CountsItsBatchOnce_WhenItAlsoSizesTheLayers(bool fused)
    {
        await System.Threading.Tasks.Task.Yield();
        var eager = Train(readsOnHost: true, compile: false, drawsAndCounts: true, fused, sized: false);
        var compiled = Train(readsOnHost: true, compile: true, drawsAndCounts: true, fused, sized: false);

        Assert.Contains("on the host while the compiled plan was traced", compiled.Miss);
        Assert.NotEmpty(eager.Statistics);
        double[] expected = eager.Losses.Concat(eager.Parameters[Steps - 1]).Concat(eager.Statistics).ToArray();
        double[] actual = compiled.Losses.Concat(compiled.Parameters[Steps - 1]).Concat(compiled.Statistics).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    /// <summary>
    /// Dropped plans are traced again. The step still counted their shapes as traced, so when the new trace was refused its
    /// draws and statistics stayed.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ATraceRefusedAfterThePlansWereDropped_IsUndoneToo()
    {
        await System.Threading.Tasks.Task.Yield();
        var original = TensorCodecOptions.Current;
        try
        {
            double[][] results = new[] { false, true }.Select(compile =>
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                CompiledTapeTrainingStep<double>.Invalidate();
                using var network = new Network(readsOnHost: true, drawsAndCounts: true);
                var reader = network.Layers.OfType<HostMeanCenteringLayer>().Single();
                reader.Reads = false;
                network.Predict(Batch(0, 6));
                network.SetTrainingMode(true);
                var layers = network.Layers.OfType<ITrainableLayer<double>>().ToList();
                var loss = new MeanSquaredErrorLoss<double>();
                void Step(int batch) => CompiledTapeTrainingStep<double>.Step(layers, Batch(batch, 6), Batch(batch + 7, 2), 0.01,
                    x => network.Layers.Aggregate(x, (value, layer) => layer.Forward(value)), loss.ComputeTapeLoss);
                Step(0);
                CompiledTapeTrainingStep<double>.Invalidate();
                reader.Reads = true;
                Step(1);
                return network.GetParameters().ToArray().Concat(Statistics(network)).ToArray();
            }).ToArray();
            for (int i = 0; i < results[0].Length; i++) Assert.Equal(results[0][i], results[1][i], 9);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    /// <summary>A refused trace of the plain compiled SGD step leaves its draws and statistics to the eager step.</summary>
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ARefusedTraceOfThePlainStep_LeavesItsDrawsAndStatisticsToTheEagerStep()
    {
        await System.Threading.Tasks.Task.Yield();
        var original = TensorCodecOptions.Current;
        try
        {
            double[][] results = new[] { false, true }.Select(compile =>
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                CompiledTapeTrainingStep<double>.Invalidate();
                using var network = new Network(readsOnHost: true, drawsAndCounts: true);
                network.Predict(Batch(0, 6));
                network.SetTrainingMode(true);
                var layers = network.Layers.OfType<ITrainableLayer<double>>().ToList();
                var loss = new MeanSquaredErrorLoss<double>();
                for (int step = 0; step < Steps; step++)
                    CompiledTapeTrainingStep<double>.Step(layers, Batch(step, 6), Batch(step + 7, 2), 0.01,
                        x => network.Layers.Aggregate(x, (value, layer) => layer.Forward(value)), loss.ComputeTapeLoss);
                return network.GetParameters().ToArray().Concat(Statistics(network)).ToArray();
            }).ToArray();
            for (int i = 0; i < results[0].Length; i++) Assert.Equal(results[0][i], results[1][i], 9);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    /// <summary>
    /// An accumulated step whose trace is refused runs all its micro-batches again on the eager tape: also those before the
    /// refused one, which had counted their batches and drawn their masks.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(null)]
    [InlineData(3)]
    public async System.Threading.Tasks.Task ARefusedMicroBatch_LeavesTheDrawsAndStatisticsOfTheGroupToTheEagerStep(int? onlyRows)
    {
        await System.Threading.Tasks.Task.Yield();
        var original = TensorCodecOptions.Current;
        try
        {
            double[][] results = new[] { false, true }.Select(compile =>
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                CompiledTapeTrainingStep<double>.Invalidate();
                using var network = new Network(readsOnHost: true, drawsAndCounts: true);
                network.Layers.OfType<HostMeanCenteringLayer>().Single().OnlyRows = onlyRows;
                network.Predict(Batch(0, 6));
                for (int step = 0; step < Steps; step++)
                    network.TrainWithTapeAccumulated(new[] { 4, 4, 3 }.Select((rows, k) =>
                        (Batch(step + k, 6, rows), Batch(step + k + 7, 2, rows))).ToList());
                if (compile) Assert.Contains("on the host while the compiled plan was traced", network.LastCompiledAccumulationMiss);
                return network.GetParameters().ToArray().Concat(Statistics(network)).ToArray();
            }).ToArray();
            Assert.Equal(results[0].Length, results[1].Length);
            for (int i = 0; i < results[0].Length; i++) Assert.Equal(results[0][i], results[1][i], 9);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    /// <summary>
    /// The first batches train compiled, and only the short last batch of an epoch is read on the host. Its refused trace
    /// ended the training, because the optimizer's state was in the plan. The full batches after it, which use that state,
    /// show that it went on with the short batch's gradients.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("SGD")]
    [InlineData("Momentum")]
    [InlineData("Adam")]
    public async System.Threading.Tasks.Task AShortBatchReadOnTheHost_TrainsLikeTheUncompiledSteps(string optimizer)
    {
        await System.Threading.Tasks.Task.Yield();
        int[] batches = { 4, 4, 4, 3, 4, 4, 3, 4 };
        // Values near one: on the growing ones of Batch the weights reach millions, where rounding alone passes 9 decimals.
        static Tensor<double> Small(int step, int width, int rows)
            => new(new[] { rows, width }, new Vector<double>(Batch(step % 2, width, rows).ToArray().Select(value => 0.1 * value).ToArray()));
        var original = TensorCodecOptions.Current;
        try
        {
            double[][] results = new[] { false, true }.Select(compile =>
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                CompiledTapeTrainingStep<double>.Invalidate();
                CompiledTapeTrainingStep<double>.ResetFusedStepCount();
                using var network = new Network(readsOnHost: true, drawsAndCounts: true, optimizer: Stateful(optimizer));
                var reader = network.Layers.OfType<HostMeanCenteringLayer>().Single();
                reader.OnlyRows = 3;
                network.Predict(Batch(0, 6));
                var trained = new System.Collections.Generic.List<double>();
                int forwardsOfTheLastShortBatch = 0;
                for (int step = 0; step < batches.Length; step++)
                {
                    int before = reader.Forwards;
                    network.Train(Small(step, 6, batches[step]), Small(step + 1, 2, batches[step]));
                    if (batches[step] == 3) forwardsOfTheLastShortBatch = reader.Forwards - before;
                    trained.Add(network.GetLastLoss());
                    trained.AddRange(network.GetParameters().ToArray());
                    trained.AddRange(Statistics(network));
                }

                Assert.Equal(compile ? batches.Count(rows => rows == 4) : 0, CompiledTapeTrainingStep<double>.GetFusedStepCount());
                // The refusal is remembered: the second short batch is not traced again.
                Assert.Equal(1, forwardsOfTheLastShortBatch);
                return trained.ToArray();
            }).ToArray();
            Assert.Equal(results[0].Length, results[1].Length);
            for (int i = 0; i < results[0].Length; i++) Assert.Equal(results[0][i], results[1][i], 9);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    private static IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> Stateful(string name) => name switch
    {
        "Momentum" => new MomentumOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.01, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
            }),
        "Adam" => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.01, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
            }),
        _ => FixedSgd(),
    };

    /// <summary>The plain compiled step traced a refused batch shape again at every step.</summary>
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ThePlainStep_TracesARefusedShapeOnce()
    {
        await System.Threading.Tasks.Task.Yield();
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<double>.Invalidate();
            using var network = new Network(readsOnHost: true);
            var reader = network.Layers.OfType<HostMeanCenteringLayer>().Single();
            network.Predict(Batch(0, 6));
            network.SetTrainingMode(true);
            var layers = network.Layers.OfType<ITrainableLayer<double>>().ToList();
            var loss = new MeanSquaredErrorLoss<double>();
            void Step(int batch) => CompiledTapeTrainingStep<double>.Step(layers, Batch(batch, 6), Batch(batch + 7, 2), 0.01,
                x => network.Layers.Aggregate(x, (value, layer) => layer.Forward(value)), loss.ComputeTapeLoss);
            Step(0);
            int before = reader.Forwards;
            Step(1);
            Step(2);
            Assert.Equal(2, reader.Forwards - before);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task WithoutAHostRead_TheStepStaysCompiled()
    {
        await System.Threading.Tasks.Task.Yield();
        var eager = Train(readsOnHost: false, compile: false);
        var compiled = Train(readsOnHost: false, compile: true);

        RequireSameTraining(eager, compiled);
        Assert.True(compiled.FusedSteps == Steps, $"{compiled.FusedSteps} of {Steps} steps ran compiled; miss: {compiled.Miss}");
    }

    /// <summary>
    /// The experts' noise projection takes the width of its input (6, not the option's 128) in the first training forward,
    /// which is the trace. The plan then doesn't train the live tensors. It was declined only after its first step, and
    /// the eager step that followed trained the first batch a second time.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task TensorReplacedInTheTrace_TrainsTheFirstBatchOnce()
    {
        await Task.Yield();
        var (compiledLosses, compiledAnswers) = TrainExperts(compiled: true);
        var (losses, answers) = TrainExperts(compiled: false);
        Assert.Equal(losses.Length, compiledLosses.Length);
        for (int i = 0; i < losses.Length; i++) Assert.Equal(losses[i], compiledLosses[i], 12);
        for (int i = 0; i < answers.Length; i++) Assert.Equal(answers[i], compiledAnswers[i], 12);
    }

    private static (double[] Losses, double[] Answers) TrainExperts(bool compiled)
    {
        const int rows = 8, columns = 6, classes = 4;
        var original = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
        try
        {
            using var network = new MixtureOfExpertsNeuralNetwork<double>(new MixtureOfExpertsOptions<double>(),
                new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
                    inputSize: columns, outputSize: classes) { RandomSeed = 401 },
                new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.001, UseAdaptiveBetas = false }));
            var random = new Random(3);
            var losses = new double[Steps];
            var x = new Tensor<double>(new[] { rows, columns });
            for (int step = 0; step < Steps; step++)
            {
                x = new Tensor<double>(Enumerable.Range(0, rows * columns)
                    .Select(_ => step + (1 + step) * (2 * random.NextDouble() - 1)).ToArray(), new[] { rows, columns });
                var y = new Tensor<double>(new[] { rows, classes });
                for (int r = 0; r < rows; r++) y[r, step % 3 + r % 2] = 1;
                network.SetTrainingMode(true);
                network.Train(x, y);
                losses[step] = network.GetLastLoss();
            }

            network.SetTrainingMode(false);
            return (losses, network.Predict(x).ToArray());
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
        }
    }
}
