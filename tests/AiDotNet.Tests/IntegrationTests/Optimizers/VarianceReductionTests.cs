using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// Stochastic variance-reduced gradient (SVRG; Johnson &amp; Zhang, 2013) through
/// <see cref="GradientBasedOptimizerOptions{T, TInput, TOutput}.VarianceReduction"/>.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class VarianceReductionTests
{
    private const int InDim = 4;
    private const int Classes = 3;
    private const int N = 48;

    // ---- Exactness: one SGD step equals w - lr * (g + g_full - g_anchor), computed by hand ----

    private static FeedForwardNeuralNetwork<double> LinearRegressor()
    {
        var layers = new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        };
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 2, outputSize: 1, layers: layers);
        return new FeedForwardNeuralNetwork<double>(arch, lossFunction: new MeanSquaredErrorLoss<double>());
    }

    private static double Predict(FeedForwardNeuralNetwork<double> model, double[] x)
        => model.Predict(new Tensor<double>(new[] { 1, 2 }, new Vector<double>(x)))[0];

    // The model is linear in its parameters: pred(x) = theta . phi(x). phi_k(x) = pred(x; e_k) - pred(x; 0) for any layout.
    private static double[] Features(FeedForwardNeuralNetwork<double> model, double[] x, int count)
    {
        var saved = model.GetParameters();
        model.SetParameters(new Vector<double>(new double[count]));
        double zero = Predict(model, x);
        var phi = new double[count];
        for (int k = 0; k < count; k++)
        {
            var e = new double[count];
            e[k] = 1.0;
            model.SetParameters(new Vector<double>(e));
            phi[k] = Predict(model, x) - zero;
        }
        model.SetParameters(saved);
        return phi;
    }

    // Gradient of mean((theta . phi(x_i) - y_i)^2) over the rows.
    private static double[] MseGradient(double[] theta, double[][] phis, double[] ys)
    {
        var g = new double[theta.Length];
        for (int i = 0; i < phis.Length; i++)
        {
            double residual = phis[i].Zip(theta, (a, b) => a * b).Sum() - ys[i];
            for (int k = 0; k < g.Length; k++) g[k] += 2.0 * residual * phis[i][k] / phis.Length;
        }
        return g;
    }

    private static Tensor<double> Rows(double[][] rows)
        => new(new[] { rows.Length, rows[0].Length }, new Vector<double>(rows.SelectMany(r => r).ToArray()));

    [Fact(Timeout = 120000)]
    public async Task Sgd_step_equals_hand_computed_variance_reduced_update()
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            const double lr = 0.05;
            using var model = LinearRegressor();
            var xs = new[]
            {
                new[] { 1.0, 2.0 }, new[] { -1.0, 0.5 }, new[] { 0.3, -0.7 },
                new[] { 2.0, 1.0 }, new[] { -0.4, -1.2 },
            };
            var ys = new[] { 1.0, -0.5, 0.25, 2.0, -1.0 };
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = lr,
                    UseAdaptiveLearningRate = false,
                    EnableGradientClipping = false,
                    VarianceReduction = new VarianceReductionOptions { StartEpoch = 0, RefreshEveryEpochs = 1 },
                });
            model.SetBaseTrainOptimizer(optimizer);
            using var noClip = model.ScopeMaxGradNormOverride(0.0);

            // Refresh at the anchor over two batches (3 + 2 rows), weighted by batch size.
            Assert.True(optimizer.BeginVarianceReductionEpoch(0));
            using (var refresh = model.BeginVarianceReductionRefresh(optimizer))
            {
                refresh.Accumulate(Rows(xs.Take(3).ToArray()), Rows(ys.Take(3).Select(y => new[] { y }).ToArray()), 3);
                refresh.Accumulate(Rows(xs.Skip(3).ToArray()), Rows(ys.Skip(3).Select(y => new[] { y }).ToArray()), 2);
                refresh.Complete();
            }

            int count = model.GetParameters().Length;
            var anchor = model.GetParameters().ToArray();
            var phis = xs.Select(x => Features(model, x, count)).ToArray();
            double[] gFull = MseGradient(anchor, phis, ys);

            // Move away from the anchor, then take one step on the first two rows.
            var w = anchor.Select((a, k) => a + 0.1 * (k + 1)).ToArray();
            model.SetParameters(new Vector<double>(w));
            var batchPhis = phis.Take(2).ToArray();
            var batchYs = ys.Take(2).ToArray();
            double[] g = MseGradient(w, batchPhis, batchYs);
            double[] gAnchor = MseGradient(anchor, batchPhis, batchYs);
            var expected = w.Select((wk, k) => wk - lr * (g[k] + gFull[k] - gAnchor[k])).ToArray();

            model.Train(Rows(xs.Take(2).ToArray()), Rows(batchYs.Select(y => new[] { y }).ToArray()));

            var actual = model.GetParameters().ToArray();
            for (int k = 0; k < count; k++) Assert.Equal(expected[k], actual[k], 10);

            // The plain step differs: the correction did engage.
            var plain = w.Select((wk, k) => wk - lr * g[k]).ToArray();
            Assert.True(plain.Zip(actual, (a, b) => Math.Abs(a - b)).Max() > 1e-6);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Options_validate_ranges_and_carry_through_the_options_copy()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new VarianceReductionOptions { StartEpoch = -1 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new VarianceReductionOptions { RefreshEveryEpochs = 0 }.Validate());
        new VarianceReductionOptions().Validate();

        var source = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            VarianceReduction = new VarianceReductionOptions { StartEpoch = 250, RefreshEveryEpochs = 5 },
        };
        var copy = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>(source);
        var copied = Assert.IsType<VarianceReductionOptions>(copy.VarianceReduction);
        // The copy owns its own settings: changing it must not change the source optimizer's schedule.
        Assert.NotSame(source.VarianceReduction, copied);
        Assert.Equal(250, copied.StartEpoch);
        Assert.Equal(5, copied.RefreshEveryEpochs);
        copied.StartEpoch = 7;
        Assert.Equal(250, source.VarianceReduction.StartEpoch);
        Assert.Null(new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>().VarianceReduction);
    }

    [Fact]
    public void A_step_without_an_announced_epoch_fails_loudly()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            using var model = LinearRegressor();
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    VarianceReduction = new VarianceReductionOptions(),
                });
            model.SetBaseTrainOptimizer(optimizer);
            var x = Rows(new[] { new[] { 1.0, 2.0 } });
            var y = Rows(new[] { new[] { 1.0 } });
            Assert.Throws<NotSupportedException>(() => model.Train(x, y));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    // ---- AiModelBuilder integration: streaming and in-memory ----

    private static FeedForwardNeuralNetwork<float> Classifier()
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: InDim, outputSize: Classes, layers: layers);
        return new FeedForwardNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }

    private static (Tensor<float>[] Xs, Tensor<float>[] Ys) Samples(int seed)
    {
        var rng = new Random(seed);
        var xs = new Tensor<float>[N];
        var ys = new Tensor<float>[N];
        for (int i = 0; i < N; i++)
        {
            var x = new Tensor<float>(new[] { InDim });
            for (int d = 0; d < InDim; d++) x[d] = (float)(rng.NextDouble() * 2 - 1);
            int label = x[0] + x[1] > 0.4f ? 2 : x[0] - x[2] > 0f ? 1 : 0;
            var y = new Tensor<float>(new[] { Classes });
            y[label] = 1f;
            xs[i] = x;
            ys[i] = y;
        }

        return (xs, ys);
    }

    private static Tensor<float> Stack(Tensor<float>[] rows)
    {
        int width = rows[0].Length;
        var values = new float[rows.Length * width];
        for (int i = 0; i < rows.Length; i++) rows[i].Data.Span.CopyTo(values.AsSpan(i * width, width));
        return new Tensor<float>(new[] { rows.Length, width }, new Vector<float>(values));
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Adam(int epochs, bool varianceReduction) =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.02,
            MaxIterations = epochs,
            BatchSize = 8,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            UseTrainingLossAsFitness = true,
            VarianceReduction = varianceReduction
                ? new VarianceReductionOptions { StartEpoch = 2, RefreshEveryEpochs = 1 }
                : null,
        });

    private static float[] InitialParameters()
    {
        using var reference = Classifier();
        var p = reference.GetParameters().ToArray();
        Assert.True(p.Length > 0);
        return p;
    }

    private static async Task<float[]> TrainStreaming(float[] initial, int epochs, bool varianceReduction)
    {
        var (xs, ys) = Samples(seed: 3);
        using var model = Classifier();
        model.SetParameters(new Vector<float>(initial));
        var optimizer = Adam(epochs, varianceReduction);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(N, (i, _) => Task.FromResult((xs[i], ys[i])), 8),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7 })
            .BuildAsync();
        Assert.Equal(varianceReduction && epochs > 2, optimizer.HasVarianceReductionAnchor);
        return model.GetParameters().ToArray();
    }

    private static async Task<float[]> TrainInMemory(float[] initial, int epochs, bool varianceReduction)
    {
        var (xs, ys) = Samples(seed: 3);
        using var model = Classifier();
        model.SetParameters(new Vector<float>(initial));
        var optimizer = Adam(epochs, varianceReduction);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .BuildAsync(Stack(xs), Stack(ys));
        Assert.Equal(varianceReduction && epochs > 2, optimizer.HasVarianceReductionAnchor);
        Assert.NotNull(result.Model);
        // The optimizer trains its working network in place through the last epoch (the result carries the best epoch).
        var trained = optimizer.Model ?? throw new InvalidOperationException("The optimizer has no model.");
        return trained.GetParameters().ToArray();
    }

    private static void AssertEngagesAfterStartEpochOnly(float[] beforeOff, float[] beforeOn, float[] afterOff, float[] afterOn)
    {
        Assert.Equal(beforeOff, beforeOn);
        Assert.True(beforeOff.Zip(afterOff, (a, b) => Math.Abs(a - b)).Max() > 1e-6f,
            "The later epochs did not train (the run stopped at the start epoch).");
        Assert.All(afterOn, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        Assert.True(afterOff.Zip(afterOn, (a, b) => Math.Abs(a - b)).Max() > 1e-6f,
            "Variance reduction did not change training after its start epoch.");
    }

    private static async Task AssertStreaming()
    {
        var initial = InitialParameters();
        AssertEngagesAfterStartEpochOnly(
            await TrainStreaming(initial, epochs: 2, varianceReduction: false),
            await TrainStreaming(initial, epochs: 2, varianceReduction: true),
            await TrainStreaming(initial, epochs: 4, varianceReduction: false),
            await TrainStreaming(initial, epochs: 4, varianceReduction: true));
    }

    [Fact(Timeout = 300000)]
    public async Task Streaming_builder_engages_variance_reduction_from_its_start_epoch()
    {
        await Task.Yield();
        await AssertStreaming();
    }

    [Fact(Timeout = 300000)]
    public async Task InMemory_builder_engages_variance_reduction_from_its_start_epoch()
    {
        await Task.Yield();
        var initial = InitialParameters();
        AssertEngagesAfterStartEpochOnly(
            await TrainInMemory(initial, epochs: 2, varianceReduction: false),
            await TrainInMemory(initial, epochs: 2, varianceReduction: true),
            await TrainInMemory(initial, epochs: 4, varianceReduction: false),
            await TrainInMemory(initial, epochs: 4, varianceReduction: true));
    }

    [SkippableFact(Timeout = 600000)]
    [Trait("Category", "GPU")]
    public async Task Gpu_streaming_builder_engages_variance_reduction_from_its_start_epoch()
    {
        await Task.Yield();
        DirectGpuTensorEngine? gpu = null;
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        var previous = AiDotNetEngine.Current;
        try
        {
            // The test assembly sets the AIDOTNET_DISABLE_GPU opt-out at load; lift it for this run.
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            try
            {
                var candidate = new DirectGpuTensorEngine();
                if (candidate.SupportsGpu && candidate.IsGpuAvailable) gpu = candidate;
                else candidate.Dispose();
            }
            catch
            {
                // no GPU backend on this host
            }

            Skip.If(gpu is null, "No GPU engine available on this host.");
            AiDotNetEngine.Current = gpu ?? throw new InvalidOperationException("unreachable: skipped above");
            await AssertStreaming();
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
            gpu?.Dispose();
        }
    }
}
