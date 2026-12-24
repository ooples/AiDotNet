using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

[Collection("EngineCurrentGlobalState")]
public class TapeOptimizerGpuReviewRegressionTests
{
    private sealed class MutableMomentum : MomentumOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public MutableMomentum() : base(null, new MomentumOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.1, InitialMomentum = 0.9, EnableGradientClipping = false
        }) { }

        public void SetRate(float rate) => CurrentLearningRate = rate;
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void DeviceSteps_PreserveLearningRateAndStateAcrossHostFallback(bool momentum)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "GPU engine unavailable.");
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var parameter = gpu.TensorMultiplyScalar(new Tensor<float>(new[] { 1f, 2f }, new[] { 2 }), 1f);
            var optimizer = momentum ? (AiDotNet.Interfaces.IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>)new MutableMomentum()
                : new AdaDeltaOptimizer<float, Tensor<float>, Tensor<float>>(null,
                    new AdaDeltaOptimizerOptions<float, Tensor<float>, Tensor<float>>
                    { InitialLearningRate = 0.01, Rho = 0.9, Epsilon = 1e-6, EnableGradientClipping = false });
            var expected = new[] { 1.0, 2.0 };
            var velocity = new double[2];
            var accumulatedGrad = new double[2];
            var accumulatedUpdate = new double[2];
            for (int step = 0; step < 3; step++)
            {
                float rate = momentum ? new[] { 0.1f, 0.01f, 0.2f }[step] : 0.01f;
                if (optimizer is MutableMomentum mutable) mutable.SetRate(rate);
                if (step == 2) AiDotNetEngine.Current = new CpuEngine();
                var gradient = new Tensor<float>(new[] { 0.5f, -0.25f }, new[] { 2 });
                if (step < 2) gradient = gpu.TensorMultiplyScalar(gradient, 1f);
                optimizer.Step(new TapeStepContext<float>(new[] { parameter },
                    new Dictionary<Tensor<float>, Tensor<float>> { [parameter] = gradient }, 0f));
                for (int i = 0; i < 2; i++)
                {
                    double g = i == 0 ? 0.5 : -0.25;
                    if (momentum)
                    {
                        velocity[i] = 0.9 * velocity[i] + g;
                        expected[i] -= rate * velocity[i];
                    }
                    else
                    {
                        accumulatedGrad[i] = 0.9 * accumulatedGrad[i] + 0.1 * g * g;
                        double update = Math.Sqrt(accumulatedUpdate[i] + 1e-6) / Math.Sqrt(accumulatedGrad[i] + 1e-6) * g;
                        accumulatedUpdate[i] = 0.9 * accumulatedUpdate[i] + 0.1 * update * update;
                        expected[i] -= rate * update;
                    }
                }
            }
            var actual = parameter.ToArray();
            for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 1e-5);
        }
        finally { AiDotNetEngine.Current = saved; }
    }
}

/// <summary>
/// <see cref="MuonOptimizerOptions{T, TInput, TOutput}.OrthogonalizeEmbeddingAndHead"/>, on one step of a bound network: by
/// default the token embedding (tied to the output head here) takes the AdamW step, and with the option it takes the
/// orthogonalized step, while the learned positional table stays on AdamW either way.
/// </summary>
public class MuonEmbeddingOrthogonalizationTests
{
    private static Tensor<double> RandomMatrix(int rows, int cols, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(new[] { rows, cols });
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                t[i, j] = rng.NextDouble() * 2.0 - 1.0;
        return t;
    }

    /// <summary>
    /// The batched Newton-Schulz the step uses for same-shape matrices is the per-matrix iteration on every slice: each
    /// slice normalized by its own norm (the slices here differ in scale by 100x), the same polynomial steps.
    /// </summary>
    [Fact]
    public void BatchedNewtonSchulz_MatchesPerMatrix()
    {
        var engine = new CpuEngine();
        const double a = 3.4445, b = -4.7750, c = 2.0315, eps = 1e-7;
        var slices = new[] { RandomMatrix(6, 10, 1), RandomMatrix(6, 10, 2), RandomMatrix(6, 10, 3) };
        for (int i = 0; i < slices[1].Length; i++) slices[1].SetFlat(i, slices[1].GetFlat(i) * 100.0);

        var batched = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulzBatched(
            engine, engine.TensorStack(slices, 0), 5, a, b, c, eps);
        Assert.Equal(new[] { 3, 6, 10 }, batched.Shape.ToArray());
        var unstacked = engine.TensorUnstack(batched, 0);
        for (int k = 0; k < slices.Length; k++)
        {
            var single = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulz(
                engine, slices[k], 5, a, b, c, eps);
            for (int i = 0; i < single.Length; i++)
                Assert.Equal(single.GetFlat(i), unstacked[k].GetFlat(i), 10);
        }
    }

    private const int Vocab = 16;
    private const int Width = 8;
    private const int Seq = 4;
    private const int Samples = 32;
    private const double LearningRate = 1e-3;

    private static (NeuralNetwork<float> Net, EmbeddingLayer<float> Embedding, LearnedPositionalEmbeddingLayer<float> Positions) CreateModel()
    {
        var embedding = new EmbeddingLayer<float>(Vocab, Width);
        var positions = new LearnedPositionalEmbeddingLayer<float>(Seq, Width);
        var layers = new List<ILayer<float>>
        {
            embedding,
            positions,
            new DenseLayer<float>(Width, (IActivationFunction<float>)new TanhActivation<float>()),
            new TiedEmbeddingHeadLayer<float>(embedding),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple, inputSize: Seq, outputSize: Vocab, layers: layers) { RandomSeed = 5 };
        var net = new NeuralNetwork<float>(architecture, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, Seq }));
        return (net, embedding, positions);
    }

    private static MuonOptimizerOptions<float, Tensor<float>, Tensor<float>> CreateOptions(bool orthogonalizeEmbedding) =>
        new()
        {
            InitialLearningRate = LearningRate,
            WeightDecay = 0.0,
            MaxIterations = 1,
            BatchSize = Samples,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
            // Far below any gradient here, so a first AdamW step is the learning rate times the gradient's sign.
            Epsilon = 1e-20,
            OrthogonalizeEmbeddingAndHead = orthogonalizeEmbedding,
        };

    /// <summary>
    /// The fraction of changed entries of <paramref name="before"/> -> <paramref name="after"/> whose change is the
    /// learning rate itself: every changed entry for a first AdamW step (m/sqrt(v) is the gradient's sign), few for an
    /// orthogonalized one.
    /// </summary>
    private static double FractionAtLearningRate(float[] before, float[] after)
    {
        int changed = 0, atLr = 0;
        for (int i = 0; i < before.Length; i++)
        {
            double delta = Math.Abs(after[i] - before[i]);
            if (delta < 1e-7) continue;
            changed++;
            if (Math.Abs(delta - LearningRate) < 2e-5) atLr++;
        }

        Assert.True(changed > 0, "The table did not move.");
        LastStats = $"{changed}/{before.Length} entries changed, {atLr} by the learning rate";
        return atLr / (double)changed;
    }

    private static string LastStats = "";

    private sealed class StepResult
    {
        public MuonOptimizerOptions<float, Tensor<float>, Tensor<float>> Options { get; set; } = new();
        public int[] EmbeddingShape { get; set; } = Array.Empty<int>();
        public float[] EmbeddingBefore { get; set; } = Array.Empty<float>();
        public float[] EmbeddingAfter { get; set; } = Array.Empty<float>();
        public float[] EmbeddingGradient { get; set; } = Array.Empty<float>();
        public float[] PositionsBefore { get; set; } = Array.Empty<float>();
        public float[] PositionsAfter { get; set; } = Array.Empty<float>();
        public float[] PositionsGradient { get; set; } = Array.Empty<float>();
    }

    // One Muon step on the bound network's own parameter tensors with a fixed gradient for each.
    private static StepResult RunOneStep(bool orthogonalizeEmbedding)
    {
        var (net, embedding, positions) = CreateModel();
        var options = CreateOptions(orthogonalizeEmbedding);
        var muon = new MuonOptimizer<float, Tensor<float>, Tensor<float>>(net, options);
        var parameters = new List<Tensor<float>>();
        foreach (var layer in net.Layers)
            if (layer is LayerBase<float> owner)
                foreach (var leaf in new[] { owner }.Concat(owner.GetSubLayers().OfType<LayerBase<float>>()))
                    foreach (var t in leaf.GetTrainableParameters())
                        if (!parameters.Exists(existing => ReferenceEquals(existing, t))) parameters.Add(t);
        var gradients = new Dictionary<Tensor<float>, Tensor<float>>();
        int seed = 1;
        foreach (var p in parameters)
        {
            var g = new Tensor<float>(p.Shape.ToArray());
            for (int i = 0; i < g.Length; i++) g.SetFlat(i, (float)Math.Sin(0.7 * (i + 1) * seed) * 0.1f);
            gradients[p] = g;
            seed++;
        }

        var embeddingTable = embedding.GetTrainableParameters()[0];
        var positionTable = positions.PositionTable.GetTrainableParameters()[0];
        var embeddingBefore = embeddingTable.ToArray();
        var positionsBefore = positionTable.ToArray();
        var embeddingGradient = gradients[embeddingTable].ToArray();
        var positionsGradient = gradients[positionTable].ToArray();
        muon.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<float>(parameters.ToArray(), gradients, 0f));

        return new StepResult
        {
            Options = options,
            EmbeddingShape = embeddingTable.Shape.ToArray(),
            EmbeddingBefore = embeddingBefore,
            EmbeddingAfter = embeddingTable.ToArray(),
            EmbeddingGradient = embeddingGradient,
            PositionsBefore = positionsBefore,
            PositionsAfter = positionTable.ToArray(),
            PositionsGradient = positionsGradient,
        };
    }

    // Every entry against a first AdamW step with zero weight decay: m_hat / sqrt(v_hat) is the gradient's sign, so each
    // entry moves by exactly the learning rate against its gradient. Catches a partial write as well as another rule.
    private static void AssertAdamWStep(string table, float[] before, float[] after, float[] gradient)
    {
        for (int i = 0; i < before.Length; i++)
        {
            double expected = before[i] - LearningRate * Math.Sign(gradient[i]);
            Assert.True(Math.Abs(after[i] - expected) < 1e-6,
                $"{table}[{i}]: expected the AdamW step to {expected:G9}, got {after[i]:G9} (was {before[i]:G9}).");
        }
    }

    // Every entry against Muon's first orthogonalized step: momentum starts at zero, so M = g and the Nesterov update is
    // g + mu M = (1 + mu) g; W -= lr * RmsScaleFactor * sqrt(max(m, n)) * NewtonSchulz(update).
    private static void AssertOrthogonalizedStep(StepResult r)
    {
        var o = r.Options;
        int m = r.EmbeddingShape[0], n = r.EmbeddingShape[1];
        double factor = o.UseNesterov ? 1.0 + o.Momentum : 1.0;
        var update = new Tensor<float>(new[] { m, n });
        for (int i = 0; i < update.Length; i++) update.SetFlat(i, (float)(r.EmbeddingGradient[i] * factor));
        var ortho = MuonOptimizer<float, Tensor<float>, Tensor<float>>.OrthogonalizeNewtonSchulz(
            new AiDotNet.Tensors.Engines.CpuEngine(), update, o.NewtonSchulzSteps,
            o.NewtonSchulzA, o.NewtonSchulzB, o.NewtonSchulzC, o.Epsilon).ToArray();
        double scale = LearningRate * o.RmsScaleFactor * Math.Sqrt(Math.Max(m, n));
        double largest = ortho.Max(v => Math.Abs(v)) * scale;
        for (int i = 0; i < ortho.Length; i++)
        {
            double expected = r.EmbeddingBefore[i] - scale * ortho[i];
            Assert.True(Math.Abs(r.EmbeddingAfter[i] - expected) <= 1e-3 * largest + 1e-7,
                $"embedding[{i}]: expected the orthogonalized step to {expected:G9}, got {r.EmbeddingAfter[i]:G9}.");
        }
    }

    [Fact]
    public void Default_EmbeddingAndPositionsTakeTheAdamWStep()
    {
        var r = RunOneStep(orthogonalizeEmbedding: false);
        double embedding = FractionAtLearningRate(r.EmbeddingBefore, r.EmbeddingAfter);
        string embeddingStats = LastStats;
        double positions = FractionAtLearningRate(r.PositionsBefore, r.PositionsAfter);
        Assert.True(embedding > 0.99, $"The embedding did not take the AdamW step ({embedding:P1}; {embeddingStats}).");
        Assert.True(positions > 0.99, $"The positional table did not take the AdamW step ({positions:P1}; {LastStats}).");
        AssertAdamWStep("embedding", r.EmbeddingBefore, r.EmbeddingAfter, r.EmbeddingGradient);
        AssertAdamWStep("positions", r.PositionsBefore, r.PositionsAfter, r.PositionsGradient);
    }

    [Fact]
    public void OrthogonalizeEmbeddingAndHead_OrthogonalizesTheEmbeddingOnly()
    {
        var r = RunOneStep(orthogonalizeEmbedding: true);
        double embedding = FractionAtLearningRate(r.EmbeddingBefore, r.EmbeddingAfter);
        string embeddingStats = LastStats;
        double positions = FractionAtLearningRate(r.PositionsBefore, r.PositionsAfter);
        Assert.True(embedding < 0.5, $"The embedding took the AdamW step ({embedding:P1}; {embeddingStats}).");
        Assert.True(positions > 0.99, $"The positional table left the AdamW step ({positions:P1}; {LastStats}).");
        AssertOrthogonalizedStep(r);
        AssertAdamWStep("positions", r.PositionsBefore, r.PositionsAfter, r.PositionsGradient);
    }

    /// <summary>
    /// A streaming build binds an optimizer constructed without a model to the configured network, as the in-memory
    /// build does. Unbound, Muon could not find the embedding and head it routes to AdamW and orthogonalized them too.
    /// </summary>
    [Fact(Timeout = 180000)]
    public async Task StreamingBuild_BindsTheOptimizerToTheModel()
    {
        var (net, _, _) = CreateModel();
        var muon = new MuonOptimizer<float, Tensor<float>, Tensor<float>>(null, CreateOptions(orthogonalizeEmbedding: false));
        Assert.Null(muon.Model);
        var xs = new Tensor<float>[Samples];
        var ys = new Tensor<float>[Samples];
        for (int i = 0; i < Samples; i++)
        {
            xs[i] = new Tensor<float>(new[] { Seq });
            ys[i] = new Tensor<float>(new[] { Seq });
            for (int t = 0; t < Seq; t++)
            {
                xs[i][t] = (i + t) % Vocab;
                ys[i][t] = (i * 3 + t) % Vocab;
            }
        }

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(net)
            .ConfigureOptimizer(muon)
            .ConfigureLossFunction(new CrossEntropyWithLogitsLoss<float>())
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), Samples),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 3 })
            .BuildAsync();

        Assert.Same(net, muon.Model);
        var adamOnly = muon.GetEmbeddingAndOutputHeadParameters();
        Assert.NotNull(adamOnly);
    }

    [Fact]
    public void Options_CopyConstructorKeepsTheSetting()
    {
        var options = new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>> { OrthogonalizeEmbeddingAndHead = true };
        Assert.True(new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>>(options).OrthogonalizeEmbeddingAndHead);
        Assert.False(new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>>().OrthogonalizeEmbeddingAndHead);
    }
}

/// <summary>
/// Muon applies its orthogonalized matrix update and its auxiliary AdamW update on the device when the engine is a GPU
/// engine. The device trajectory must match the host one, with decoupled weight decay, for parameters that start on the
/// host (as model parameters do).
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class MuonDeviceUpdateTests
{
    private const int Rows = 16, Cols = 8, Steps = 3;

    private static MuonOptimizer<float, Matrix<float>, Vector<float>> CreateMuon() =>
        new(null, new MuonOptimizerOptions<float, Matrix<float>, Vector<float>>
        {
            InitialLearningRate = 0.02,
            WeightDecay = 0.1,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });

    private static float[] Values(int n, int seed)
    {
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)Math.Sin(0.37 * (i + 1) * seed) * 0.5f;
        return v;
    }

    private static (float[] Matrix, float[] Vector) Run()
    {
        var muon = CreateMuon();
        var w = new Tensor<float>(new[] { Rows, Cols }, new Vector<float>(Values(Rows * Cols, 1)));
        var b = new Tensor<float>(new[] { Cols }, new Vector<float>(Values(Cols, 2)));
        for (int s = 1; s <= Steps; s++)
        {
            var gw = new Tensor<float>(new[] { Rows, Cols }, new Vector<float>(Values(Rows * Cols, 10 + s)));
            var gb = new Tensor<float>(new[] { Cols }, new Vector<float>(Values(Cols, 20 + s)));
            muon.Step(new TapeStepContext<float>(
                parameters: new[] { w, b },
                gradients: new Dictionary<Tensor<float>, Tensor<float>> { [w] = gw, [b] = gb },
                loss: 0f));
        }
        return (w.ToArray(), b.ToArray());
    }

    [SkippableFact]
    public void DeviceStep_MatchesHostStep_ForHostParameters()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable)
        {
            gpu.Dispose();
            Skip.If(true, "GPU engine unavailable.");
        }

        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            var (hostW, hostB) = Run();
            AiDotNetEngine.Current = gpu;
            var (deviceW, deviceB) = Run();

            var initialW = Values(Rows * Cols, 1);
            double moved = 0;
            for (int i = 0; i < hostW.Length; i++) moved = Math.Max(moved, Math.Abs(hostW[i] - initialW[i]));
            Assert.True(moved > 1e-3, $"The host steps barely moved the matrix (max change {moved:G4}).");

            // Newton-Schulz runs its matrix products in the device GEMM, so the two agree to GEMM rounding, not bits.
            for (int i = 0; i < hostW.Length; i++)
                Assert.True(Math.Abs(hostW[i] - deviceW[i]) <= 2e-3, $"matrix[{i}]: host {hostW[i]}, device {deviceW[i]}");
            for (int i = 0; i < hostB.Length; i++)
                Assert.True(Math.Abs(hostB[i] - deviceB[i]) <= 1e-5, $"vector[{i}]: host {hostB[i]}, device {deviceB[i]}");
        }
        finally
        {
            AiDotNetEngine.Current = saved;
            gpu.Dispose();
        }
    }
}
