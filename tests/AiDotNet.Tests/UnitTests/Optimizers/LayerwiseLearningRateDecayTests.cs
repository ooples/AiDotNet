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
                new DINOv3Options
                {
                    ImageSize = 8, PatchSize = 4, EmbeddingDim = 8, NumLayers = Blocks, NumHeads = 2, Seed = 11,
                    DropoutRate = 0.0, EmaDecay = 0.0, EvalWithEmaWeights = false,
                    ImageMean = new[] { 0.0, 0.0, 0.0 }, ImageStd = new[] { 1.0, 1.0, 1.0 },
                },
                optimizer)
        {
            SetLossFunction(new MeanSquaredErrorLoss<double>());
        }

        public override double MaxGradNormValue => 0.0;
        public bool CanCompile { get; set; } = true;
        protected override bool SupportsFusedCompiledTraining => CanCompile;
        protected override IReadOnlyList<TrainingObjective<double>>? DefineTrainingObjectives(Tensor<double> input, Tensor<double> expected) => null;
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

    [Fact]
    public void LosingFusedSupportAfterCommit_RejectsAnEagerUpdate() => Run(true, () =>
    {
        var model = Twin(null, AdamW());
        var (x, y) = Batch(model, 0);
        model.Train(x, y);
        AssertPath(true);
        var before = Weights(model);
        model.CanCompile = false;
        var error = Assert.Throws<InvalidOperationException>(() => model.Train(x, y));
        Assert.Contains("optimizer moments", error.Message);
        AssertClose(before, Weights(model), 0.0);
    });

    [Fact]
    public void GroupedL2_ChangingTheBiasExemptionChangesThePlanKeyAndTheDecay()
    {
        var options = Options(scheduled: false);
        options.LayerwiseLearningRateDecay = 1.0;
        options.ExcludeBiasAndNormFromWeightDecay = false;
        var optimizer = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        using var model = WithoutDepthGroups(optimizer);
        model.Predict(Filled(1, 3, 4));
        var tensors = model.CollectModelTrainableTensors();
        var parameters = new[] { tensors.First(t => t.Rank == 1), tensors.First(t => t.Rank == 2) };
        FusedParameterGroupPolicy<double> Policy() =>
            FusedParameterGroupPolicy<double>.Create(optimizer, model, WeightDecay, gradientDecay: true)!;

        var initial = Policy();
        Assert.Equal(initial.Key, Policy().Key);
        options.ExcludeBiasAndNormFromWeightDecay = true;
        var changed = Policy();
        Assert.NotEqual(initial.Key, changed.Key);
        // Both policies resolve after mutation, so the old one must still apply its saved rule.
        var before = initial.Resolve(parameters)!;
        Assert.Equal(WeightDecay, before.WeightDecays[before.Assignments[0]]);
        var after = changed.Resolve(parameters)!;
        Assert.Equal(0.0, after.WeightDecays[after.Assignments[0]]);
        Assert.Equal(WeightDecay, after.WeightDecays[after.Assignments[1]]);
    }

    /// <summary>Plain SGD that records the rate factor each parameter is said to train at during the step.</summary>
    private sealed class FactorProbe(StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> options)
        : StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null, options)
    {
        public Dictionary<Tensor<double>, double> Seen { get; } =
            new(AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance);

        protected override void StepCore(TapeStepContext<double> context)
        {
            foreach (var parameter in context.Parameters) Seen[parameter] = LayerLearningRateFactor(parameter);
            base.StepCore(context);
        }
    }

    /// <summary>An optimizer that bounds its own change divides the bound by this factor, so it has to know the decay.</summary>
    [Fact]
    public void AStepKnowsTheFactorOfEachParameter() => Run(false, () =>
    {
        var probe = new FactorProbe(new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = Rate, EnableGradientClipping = false, LayerwiseLearningRateDecay = LayerDecay,
        });
        var model = Twin(null, probe);
        var (x, y) = Batch(model, 0);
        model.Train(x, y);

        var expected = model.LearningRateDepthFactors(LayerDecay);
        Assert.NotNull(expected);
        if (expected is null) return;
        Assert.NotEmpty(probe.Seen);
        Assert.Contains(probe.Seen.Values, factor => factor < 1.0);
        foreach (var entry in probe.Seen)
            Assert.Equal(expected.TryGetValue(entry.Key, out double factor) ? factor : 1.0, entry.Value, 12);
    });

    /// <summary>Square dense layers of one size; the second one takes no weight decay.</summary>
    private sealed class SquareStack(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> optimizer)
        : NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 4,
                layers: Enumerable.Range(0, 4).Select(_ => (ILayer<double>)new DenseLayer<double>(
                    4, (IActivationFunction<double>)new IdentityActivation<double>())).ToList()) { RandomSeed = 7 },
            optimizer)
    {
        protected override bool ExcludesFromWeightDecay(ILayer<double> layer) => ReferenceEquals(layer, Layers[1]);
    }

    /// <summary>Muon updates matrices of one shape together, and each of them still takes its own weight decay.</summary>
    [Fact]
    public void Muon_DecaysEachMatrixOfABatchByItsOwnRule() => Run(false, () =>
    {
        SquareStack Model(double decay)
        {
            var model = new SquareStack(new MuonOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = Rate, WeightDecay = decay, ExcludeBiasAndNormFromWeightDecay = true,
                }));
            model.Predict(Filled(1, 3, 4));
            return model;
        }

        var plain = Model(0.0);
        var decayed = Model(WeightDecay);
        decayed.SetParameters(plain.GetParameters());
        var start = plain.Layers.Select(layer => TensorsOf(layer).Select(tensor => tensor.ToArray()).ToArray()).ToArray();
        plain.Train(Filled(1, 3, 4), Filled(2, 3, 4));
        decayed.Train(Filled(1, 3, 4), Filled(2, 3, 4));

        for (int layer = 0; layer < start.Length; layer++)
        {
            var without = TensorsOf(plain.Layers[layer]).ToArray();
            var with = TensorsOf(decayed.Layers[layer]).ToArray();
            for (int p = 0; p < without.Length; p++)
            {
                double decay = layer == 1 || without[p].Rank <= 1 ? 0.0 : WeightDecay;
                var expected = without[p].ToArray().Zip(start[layer][p], (after, before) => after - Rate * decay * before).ToArray();
                AssertClose(new[] { expected }, new[] { with[p].ToArray() });
            }
        }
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
    public void DirectOptimize_RejectsUnsupportedLayerDecayBeforeChangingWeights()
    {
        var model = WithoutDepthGroups(AdamW());
        var x = Filled(1, 3, 4);
        var y = Filled(2, 3, 2);
        model.Predict(x);
        var before = model.GetParameters().ToArray();
        var options = new ADMMOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            LayerwiseLearningRateDecay = LayerDecay, MaxIterations = 1,
        };
        var optimizer = new ADMMOptimizer<double, Tensor<double>, Tensor<double>>(model, options);
        var data = new AiDotNet.Models.Inputs.OptimizationInputData<double, Tensor<double>, Tensor<double>>
        {
            XTrain = x, XValidation = x, XTest = x,
            YTrain = y, YValidation = y, YTest = y,
        };
        var error = Assert.Throws<InvalidOperationException>(() => optimizer.Optimize(data));
        Assert.Contains("LayerwiseLearningRateDecay", error.Message);
        Assert.Equal(before, model.GetParameters().ToArray());
    }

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

        static async Task<string?> NoticeOfBuild(AdamWOptimizer<double, Tensor<double>, Tensor<double>> optimizer)
        {
            var model = WithoutDepthGroups(optimizer);
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(
                    new AiDotNet.Data.Loaders.StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                        16, (i, _) => Task.FromResult((Filled(i, 4), Filled(i + 30, 2))), 4),
                    new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { Seed = 7, MaxSteps = 2 })
                .BuildAsync();
            return model.LayerwiseDecayNotice;
        }

        Assert.Contains("was not applied", await NoticeOfBuild(Optimizer(decay: null, paperDecay: LayerDecay)));

        var error = await Assert.ThrowsAnyAsync<Exception>(() => NoticeOfBuild(Optimizer(decay: LayerDecay, paperDecay: null)));
        Assert.Contains("LayerwiseLearningRateDecay", error.ToString());

        Assert.Null(await NoticeOfBuild(Optimizer(decay: 1.0, paperDecay: LayerDecay)));
    }

    private static NeuralNetworkArchitecture<double> Picture32 => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 32, 32, 3, 0);

    private interface IDepthGroups
    {
        IReadOnlyList<IReadOnlyList<Tensor<double>>> Groups();
    }

    private sealed class SmallSam() : AiDotNet.ComputerVision.Segmentation.Foundation.SAM<double>(Picture32,
        options: new AiDotNet.ComputerVision.Segmentation.Foundation.SAMOptions
        { NumClasses = 1, EncoderDim = 32, EncoderDepth = Blocks, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 } }), IDepthGroups
    {
        public IReadOnlyList<IReadOnlyList<Tensor<double>>> Groups() => GetLearningRateDepthGroups();
    }

    private sealed class SmallSamEncoder() : SAM<double>(Picture32,
        new SAMOptions { ImageSize = 32, EmbeddingDim = 32, NumLayers = Blocks, NumHeads = 2, MaskDecoderDim = 32 }), IDepthGroups
    {
        public IReadOnlyList<IReadOnlyList<Tensor<double>>> Groups() => GetLearningRateDepthGroups();
    }

    private sealed class SmallVim() : AiDotNet.ComputerVision.Segmentation.Mamba.VisionMamba<double>(Picture32,
        options: new AiDotNet.ComputerVision.Segmentation.Mamba.VisionMambaOptions { NumClasses = 2 }), IDepthGroups
    {
        public IReadOnlyList<IReadOnlyList<Tensor<double>>> Groups() => GetLearningRateDepthGroups();
    }

    private sealed class SmallFinBert() : AiDotNet.Finance.NLP.FinBERT<double>(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 8, outputSize: 3),
        new FinBERTOptions<double>
        {
            MaxSequenceLength = 8, VocabularySize = 16, HiddenDimension = 8, NumAttentionHeads = 2, IntermediateDimension = 16,
            NumLayers = Blocks,
        }), IDepthGroups
    {
        public IReadOnlyList<IReadOnlyList<Tensor<double>>> Groups() => GetLearningRateDepthGroups();
    }

    private sealed class SmallQwenVL(double dropout) : AiDotNet.VisionLanguage.InstructionTuned.QwenVL<double>(Picture32,
        new AiDotNet.VisionLanguage.InstructionTuned.QwenVLOptions
        {
            ImageSize = 32, VisionDim = 8, ResamplerDim = 8, DecoderDim = 8, NumVisionLayers = Blocks, NumResamplerLayers = 1,
            NumDecoderLayers = 1, NumHeads = 2, NumResamplerHeads = 2, VocabSize = 16, MaxVisualTokens = 4, DropoutRate = dropout,
        }), IDepthGroups
    {
        public IReadOnlyList<IReadOnlyList<Tensor<double>>> Groups() => GetLearningRateDepthGroups();
    }

    private sealed class SmallMplugOwl2(double dropout) : AiDotNet.VisionLanguage.InstructionTuned.MPLUGOwl2<double>(Picture32,
        new AiDotNet.VisionLanguage.InstructionTuned.MPLUGOwl2Options
        {
            ImageSize = 32, VisionDim = 8, AbstractorDim = 8, DecoderDim = 8, NumVisionLayers = Blocks, NumAbstractorLayers = 1,
            NumDecoderLayers = 1, NumHeads = 2, NumAbstractorHeads = 2, VocabSize = 16, MaxVisualTokens = 4, DropoutRate = dropout,
        }), IDepthGroups
    {
        public IReadOnlyList<IReadOnlyList<Tensor<double>>> Groups() => GetLearningRateDepthGroups();
    }

    /// <summary>
    /// A model whose paper states a layer-wise decay carries it in its own optimizer and orders its embeddings and blocks by
    /// depth: the first group is the embeddings, and no parameter is in two groups.
    /// </summary>
    [Theory]
    [InlineData("SAM", 0.8, Blocks)]
    [InlineData("SAM encoder", 0.8, Blocks)]
    [InlineData("VisionMamba", 0.92, 24)]
    [InlineData("FinBERT", 0.85, Blocks)]
    [InlineData("QwenVL", 0.95, Blocks)]
    [InlineData("QwenVL without dropout", 0.95, Blocks)]
    [InlineData("MPLUGOwl2", 0.9, Blocks)]
    [InlineData("MPLUGOwl2 without dropout", 0.9, Blocks)]
    public void PaperDecay_ReachesEveryBlockOfTheModel(string name, double decay, int blocks)
    {
        using NeuralNetworkBase<double> model = name switch
        {
            "SAM" => new SmallSam(),
            "SAM encoder" => new SmallSamEncoder(),
            "VisionMamba" => new SmallVim(),
            "FinBERT" => new SmallFinBert(),
            "QwenVL" => new SmallQwenVL(0.1),
            "QwenVL without dropout" => new SmallQwenVL(0.0),
            "MPLUGOwl2" => new SmallMplugOwl2(0.1),
            _ => new SmallMplugOwl2(0.0),
        };

        Assert.Equal(decay, PaperOptimizerFactory.Find(model)?.LayerwiseLearningRateDecay);
        // The text encoder consumes integer token ids, while the two vision stacks start
        // with a lazy projection of already embedded image patches.
        if (model is SmallFinBert)
            model.Predict(new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 1, 8 }));
        else if (model is SmallQwenVL or SmallMplugOwl2)
            model.Predict(Filled(7, 1, 4, 8));
        else
            model.MaterializeParameters();
        var groups = ((IDepthGroups)model).Groups();
        Assert.Equal(blocks + 1, groups.Count);
        Assert.All(groups, group =>
        {
            Assert.NotEmpty(group);
            Assert.Contains(group, parameter => parameter.Length > 0);
        });

        var factors = model.LearningRateDepthFactors(decay)
            ?? throw new InvalidOperationException($"{name} declares no depth groups.");
        Assert.All(factors.Values, factor => Assert.InRange(factor, Math.Pow(decay, blocks + 1) * (1 - 1e-12), decay * (1 + 1e-12)));
        Assert.Equal(blocks + 1, factors.Values.Distinct().Count());
        for (int depth = 0; depth < groups.Count; depth++)
        {
            double expected = Math.Pow(decay, groups.Count - depth);
            Assert.All(groups[depth], parameter => Assert.Equal(expected, factors[parameter], 12));
        }
        if (name is "SAM" or "SAM encoder" or "VisionMamba")
        {
            // These models also expose neck and head parameters outside the scaled backbone.
            Assert.True(factors.Count < model.Layers.SelectMany(TensorsOf).Count());
        }
    }
}
