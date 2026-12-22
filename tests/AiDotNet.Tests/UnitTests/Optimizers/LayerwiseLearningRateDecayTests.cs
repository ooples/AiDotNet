using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.VisionLanguage.Encoders;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Layer-wise learning-rate decay and the weight-decay exemption of biases and norms, as BEiT and MAE build PyTorch's
/// param_groups: with L blocks, the embeddings train at decay^(L+1), block i at decay^(L-i), the rest at the full rate, and
/// parameters with one dimension take no weight decay.
/// </summary>
[Collection("NonParallelIntegration")]
public class LayerwiseLearningRateDecayTests
{
    // All exact in single precision, in which a compiled plan takes its coefficients.
    private const double Rate = 1.0 / 64, LayerDecay = 0.75, Beta1 = 0.875, Beta2 = 0.96875, WeightDecay = 1.0 / 16;
    private const double Epsilon = 1.0 / (1 << 26);
    private const int Blocks = 2, Steps = 6;

    /// <summary>A ViT small enough to step in a test, without the model's own gradient clip.</summary>
    private sealed class SmallViT : DINOv3<double>
    {
        public SmallViT(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer)
            : base(
                new NeuralNetworkArchitecture<double>(
                    InputType.ThreeDimensional, NeuralNetworkTaskType.ImageClassification, NetworkComplexity.Simple,
                    inputHeight: 8, inputWidth: 8, inputDepth: 3, outputSize: 8) { RandomSeed = 11 },
                new DINOv3Options { ImageSize = 8, PatchSize = 4, EmbeddingDim = 8, NumLayers = Blocks, NumHeads = 2, Seed = 11 },
                optimizer)
        {
        }

        public override double MaxGradNormValue => 0.0;
    }

    private static AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> Options(bool scheduled = true) => new()
    {
        InitialLearningRate = Rate, Beta1 = Beta1, Beta2 = Beta2, Epsilon = Epsilon, WeightDecay = WeightDecay,
        EnableGradientClipping = false,
        LayerwiseLearningRateDecay = LayerDecay,
        ExcludeBiasAndNormFromWeightDecay = true,
        LearningRateScheduler = scheduled ? new StepLRScheduler(Rate, 2, 0.5) : null,
        SchedulerStepMode = SchedulerStepMode.StepPerBatch,
    };

    private static AdamWOptimizer<double, Tensor<double>, Tensor<double>> AdamW(bool scheduled = true) => new(null, Options(scheduled));

    private static (Tensor<double> X, Tensor<double> Y) Batch(SmallViT model, int step)
    {
        var x = Filled(step + 1, 2, 3, 8, 8);
        return (x, Filled(step + 50, model.Predict(x).Shape.ToArray()));
    }

    private static Tensor<double> Filled(int seed, params int[] shape)
        => new(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => Math.Sin(0.7 * i + seed)).ToArray(), shape);

    private static List<Tensor<double>> TensorsOf(ILayer<double> layer)
    {
        var tensors = new List<Tensor<double>>();
        TapeTrainingStep<double>.CollectLayerParameters(
            layer, tensors, new HashSet<Tensor<double>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance));
        return tensors;
    }

    private static double[][] Weights(SmallViT model)
        => model.Layers.SelectMany(TensorsOf).Select(tensor => tensor.ToArray()).ToArray();

    // Two models with the same weights, sized by a first forward.
    private static SmallViT Twin(SmallViT? source, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer)
    {
        var model = new SmallViT(optimizer);
        model.Predict(Filled(1, 2, 3, 8, 8));
        if (source is not null) model.SetParameters(source.GetParameters());
        return model;
    }

    private static void AssertClose(double[][] expected, double[][] actual, double tolerance = 1e-9)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int p = 0; p < expected.Length; p++)
        {
            Assert.Equal(expected[p].Length, actual[p].Length);
            for (int i = 0; i < expected[p].Length; i++)
                Assert.True(Math.Abs(expected[p][i] - actual[p][i]) <= tolerance,
                    $"parameter {p}[{i}]: expected {expected[p][i]:R}, got {actual[p][i]:R}");
        }
    }

    private static void Run(bool compile, Action body)
    {
        var engine = AiDotNetEngine.Current;
        var codec = TensorCodecOptions.Current;
        AiDotNetEngine.Current = new CpuEngine();
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
        CompiledTapeTrainingStep<double>.Invalidate();
        CompiledTapeTrainingStep<double>.ResetFusedStepCount();
        try
        {
            body();
        }
        finally
        {
            CompiledTapeTrainingStep<double>.Invalidate();
            TensorCodecOptions.SetCurrent(codec);
            AiDotNetEngine.Current = engine;
        }
    }

    private static void AssertPath(bool compile)
    {
        long fused = CompiledTapeTrainingStep<double>.GetFusedStepCount();
        if (compile)
            Assert.True(fused > 0, "the compiled path never engaged; last miss: "
                + (AiDotNet.Configuration.TrainingDiagnosticsConfig.LastFusedOptimizerMissReason ?? "(none recorded)"));
        else
            Assert.Equal(0, fused);
    }

    /// <summary>torch.optim.AdamW's update over param_groups, written out on plain arrays.</summary>
    private sealed class GroupedAdamW(SmallViT model, double secondBlockScale)
    {
        private readonly List<(Tensor<double> Tensor, double Factor, double Decay, double[] M, double[] V)> _parameters =
            model.Layers.SelectMany((layer, index) => TensorsOf(layer).Select(tensor => (
                tensor,
                // Layers: patch embedding, the blocks, final normalization.
                Math.Pow(LayerDecay, Math.Max(0, Blocks + 1 - index)) * (index == 2 ? secondBlockScale : 1.0),
                tensor.Rank <= 1 ? 0.0 : WeightDecay,
                new double[tensor.Length],
                new double[tensor.Length]))).ToList();

        private int _step;

        public void Step(Tensor<double> x, Tensor<double> y)
        {
            double[][] gradients;
            using (var tape = new GradientTape<double>())
            {
                var output = x;
                foreach (var layer in model.Layers) output = layer.Forward(output);
                var loss = new MeanSquaredErrorLoss<double>().ComputeTapeLoss(output, y);
                var computed = tape.ComputeGradients(loss, _parameters.Select(p => p.Tensor).ToArray());
                gradients = _parameters.Select(p => computed.TryGetValue(p.Tensor, out var g) ? g.ToArray() : Array.Empty<double>()).ToArray();
            }

            double rate = Rate * Math.Pow(0.5, _step / 2);
            _step++;
            for (int p = 0; p < _parameters.Count; p++)
            {
                var (tensor, factor, decay, m, v) = _parameters[p];
                if (gradients[p].Length == 0) continue;
                var values = tensor.ToArray();
                for (int i = 0; i < values.Length; i++)
                {
                    double g = gradients[p][i];
                    values[i] -= rate * factor * decay * values[i];
                    m[i] = Beta1 * m[i] + (1 - Beta1) * g;
                    v[i] = Beta2 * v[i] + (1 - Beta2) * g * g;
                    values[i] -= rate * factor * (m[i] / (1 - Math.Pow(Beta1, _step)))
                        / (Math.Sqrt(v[i] / (1 - Math.Pow(Beta2, _step))) + Epsilon);
                }

                tensor.CopyFromArray(values);
            }
        }
    }

    [Theory]
    [InlineData(false, 1.0)]
    [InlineData(true, 1.0)]
    [InlineData(false, 0.5)]
    [InlineData(true, 0.5)]
    public void ViT_TrainsLikeTorchParameterGroups(bool compile, double secondBlockScale) => Run(compile, () =>
    {
        var model = Twin(null, AdamW());
        var reference = Twin(model, null);
        if (secondBlockScale != 1.0) ((LayerBase<double>)model.Layers[2]).LearningRateScale = secondBlockScale;
        var torch = new GroupedAdamW(reference, secondBlockScale);
        for (int step = 0; step < Steps; step++)
        {
            var (x, y) = Batch(reference, step);
            reference.SetTrainingMode(true);
            torch.Step(x, y);
            model.Train(x, y);
        }

        AssertClose(Weights(reference), Weights(model));
        AssertPath(compile);
    });

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Resume_ContinuesTheRun(bool compile) => Run(compile, () =>
    {
        var whole = Twin(null, AdamW());
        var firstOptimizer = AdamW();
        var first = Twin(whole, firstOptimizer);
        for (int step = 0; step < Steps; step++)
        {
            var (x, y) = Batch(whole, step);
            whole.Train(x, y);
            if (step < Steps / 2) first.Train(x, y);
        }

        byte[] saved = firstOptimizer.Serialize();
        var resumedOptimizer = AdamW();
        var resumed = Twin(first, resumedOptimizer);
        resumedOptimizer.Deserialize(saved);
        for (int step = Steps / 2; step < Steps; step++)
        {
            var (x, y) = Batch(resumed, step);
            resumed.Train(x, y);
        }

        AssertClose(Weights(whole), Weights(resumed), 1e-12);
        AssertPath(compile);
    });

    /// <summary>L2 regularization that spares biases and norms compiles, and trains as on the eager tape.</summary>
    [Fact]
    public void L2WithExemptParameters_CompilesToTheEagerResult()
    {
        double[][] Train(bool compile)
        {
            var weights = Array.Empty<double[]>();
            Run(compile, () =>
            {
                var model = Twin(null, new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    {
                        InitialLearningRate = Rate, Beta1 = Beta1, Beta2 = Beta2, Epsilon = Epsilon, EnableGradientClipping = false,
                        ExcludeBiasAndNormFromWeightDecay = true,
                        Regularization = new AiDotNet.Regularization.L2Regularization<double, Tensor<double>, Tensor<double>>(
                            new RegularizationOptions { Strength = 0.125 }),
                    }));
                for (int step = 0; step < Steps; step++)
                {
                    var (x, y) = Batch(model, step);
                    model.Train(x, y);
                }

                AssertPath(compile);
                weights = Weights(model);
            });
            return weights;
        }

        AssertClose(Train(compile: false), Train(compile: true));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Streaming_AppliesEachParametersRateAndDecay(bool batched) => Run(false, () =>
    {
        Tensor<double>[] Layout() => new[] { Filled(1, 5), Filled(2, 2, 3), Filled(3, 3, 2) };
        var together = Layout();
        var alone = Layout();
        double[] factors = { 0.25, 0.5, 1.0 };
        var joint = new FullPrecisionStreamingAdam<double>(Rate, Beta1, Beta2, Epsilon, WeightDecay);
        joint.SetParameterGroups(
            new Dictionary<Tensor<double>, double>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance)
            { [together[0]] = factors[0], [together[1]] = factors[1] },
            new HashSet<Tensor<double>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance) { together[0] });
        var separate = factors.Select((factor, p) =>
            new FullPrecisionStreamingAdam<double>(Rate * factor, Beta1, Beta2, Epsilon, p == 0 ? 0.0 : WeightDecay)).ToArray();
        for (int step = 0; step < Steps; step++)
        {
            var gradients = together.Select((tensor, p) => Filled(100 + 10 * step + p, tensor.Shape.ToArray())).ToArray();
            joint.BeginStep();
            if (batched) joint.ApplyBatch(together, gradients);
            else for (int p = 0; p < together.Length; p++) joint.Apply(together[p], gradients[p]);
            joint.EndStep();
            for (int p = 0; p < alone.Length; p++)
            {
                separate[p].BeginStep();
                separate[p].Apply(alone[p], gradients[p]);
                separate[p].EndStep();
            }
        }

        for (int p = 0; p < alone.Length; p++) Assert.Equal(alone[p].ToArray(), together[p].ToArray());
    });

    /// <summary>A sharded step updates flat segments, so rates and exemptions must come from the parameters they belong to.</summary>
    [Theory]
    [InlineData(DistributedStrategy.ZeRO1)]
    [InlineData(DistributedStrategy.ZeRO2)]
    [InlineData(DistributedStrategy.FSDP)]
    public void TwoRanks_StepAsOneProcess(DistributedStrategy strategy) => Run(false, () =>
    {
        const int Ranks = 2;
        var single = Twin(null, null);
        var models = Enumerable.Range(0, Ranks).Select(_ => Twin(single, null)).ToArray();
        foreach (var model in models.Append(single)) ((LayerBase<double>)model.Layers[1]).LearningRateScale = 0.5;

        static AdamWOptimizer<double, Tensor<double>, Tensor<double>> For(SmallViT model)
        {
            var optimizer = AdamW(scheduled: false);
            optimizer.NoteSteppingNetwork(model);
            return optimizer;
        }

        static Dictionary<Tensor<double>, Tensor<double>> Gradients(Tensor<double>[] parameters, int step)
            => parameters.Select((tensor, p) => (tensor, gradient: Filled(1000 + 50 * step + p, tensor.Shape.ToArray())))
                .ToDictionary(pair => pair.tensor, pair => pair.gradient);

        var session = "layer_decay_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, Ranks)
            .Select(rank => (ICommunicationBackend<double>)new InMemoryCommunicationBackend<double>(rank, Ranks, session)).ToArray();
        try
        {
            Task.WhenAll(Enumerable.Range(0, Ranks).Select(rank => Task.Run(() =>
            {
                var parameters = models[rank].Layers.SelectMany(TensorsOf).ToArray();
                var optimizer = For(models[rank]);
                using var coordinator = new DistributedTapeCoordinator<double>(backends[rank], strategy);
                for (int step = 0; step < Steps; step++)
                    Assert.True(coordinator.SynchronizeUnscaleClipAndStep(
                        parameters, Gradients(parameters, step), optimizer, null, null, null, null, 0.0, null));
            }))).GetAwaiter().GetResult();
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }

        var whole = single.Layers.SelectMany(TensorsOf).ToArray();
        var singleOptimizer = For(single);
        for (int step = 0; step < Steps; step++)
            singleOptimizer.Step(new TapeStepContext<double>(whole, Gradients(whole, step), 0.0));

        foreach (var model in models) AssertClose(Weights(single), Weights(model), 1e-12);
    });

    private static NeuralNetwork<double> WithoutDepthGroups(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> optimizer)
        => new(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 2,
                layers: new List<ILayer<double>>
                {
                    new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
                }) { RandomSeed = 7 },
            optimizer);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADecayThatCannotBeApplied_FailsWhenTheUserSetIt_AndIsNotedWhenThePaperDid(bool compile) => Run(compile, () =>
    {
        var byUser = WithoutDepthGroups(AdamW());
        var error = Assert.Throws<InvalidOperationException>(() => byUser.Train(Filled(1, 3, 4), Filled(2, 3, 2)));
        Assert.Contains("LayerwiseLearningRateDecay", error.Message);

        var options = Options();
        options.LayerwiseLearningRateDecay = null;
        options.PaperLayerwiseLearningRateDecay = LayerDecay;
        var byPaper = WithoutDepthGroups(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, options));
        byPaper.Train(Filled(1, 3, 4), Filled(2, 3, 2));
        Assert.Contains("was not applied", byPaper.LayerwiseDecayNotice);

        // The user's 1 switches the paper's decay off.
        options.LayerwiseLearningRateDecay = 1.0;
        byPaper.Train(Filled(1, 3, 4), Filled(2, 3, 2));
        Assert.Null(byPaper.LayerwiseDecayNotice);
    });

    [Fact]
    public void Options_RefuseADecayOutsideTheRange_AndKeepTheOldValue()
    {
        var options = Options();
        Assert.Throws<ArgumentOutOfRangeException>(() => options.LayerwiseLearningRateDecay = 0.0);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.LayerwiseLearningRateDecay = 1.5);
        Assert.Equal(LayerDecay, options.LayerwiseLearningRateDecay);
    }

    /// <summary>Through the builder: the user's decay reaches the training, and one that cannot be applied fails the build.</summary>
    [Fact(Timeout = 120000)]
    public async Task Builder_AppliesTheOptimizersDecayOption()
    {
        static AdamWOptimizer<double, Tensor<double>, Tensor<double>> Optimizer(double? decay, double? paperDecay)
        {
            var options = Options(scheduled: false);
            options.LayerwiseLearningRateDecay = decay;
            options.PaperLayerwiseLearningRateDecay = paperDecay;
            options.MaxIterations = 1;
            options.BatchSize = 4;
            return new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        }

        static Task<AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
            AdamWOptimizer<double, Tensor<double>, Tensor<double>> optimizer)
            => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(WithoutDepthGroups(optimizer))
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(
                    new AiDotNet.Data.Loaders.StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                        16, (i, _) => Task.FromResult((Filled(i, 4), Filled(i + 30, 2))), 4),
                    new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { Seed = 7, MaxSteps = 2 })
                .BuildAsync();

        var result = await Build(Optimizer(decay: null, paperDecay: LayerDecay));
        Assert.Contains(result.TrainingNotices, notice => notice.Contains("was not applied"));

        var error = await Assert.ThrowsAnyAsync<Exception>(() => Build(Optimizer(decay: LayerDecay, paperDecay: null)));
        Assert.Contains("LayerwiseLearningRateDecay", error.ToString());

        Assert.DoesNotContain((await Build(Optimizer(decay: 1.0, paperDecay: LayerDecay))).TrainingNotices,
            notice => notice.Contains("was not applied"));
    }
}
