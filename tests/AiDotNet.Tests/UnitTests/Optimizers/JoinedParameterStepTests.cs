using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using AiDotNet.Tests.UnitTests.MetaLearning.Helpers;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Models that hold their parameters in one vector (regressions, meta-learners, shards) train through the same tape
/// step as neural networks.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class JoinedParameterStepTests
{
    [Fact]
    public void DirectOptimize_RefusesUnsupportedLayerwiseDecayBeforeUpdatingTheModel()
    {
        var model = new LinearVectorModel(2);
        var original = model.GetParameters().ToArray();
        var optimizer = new BFGSOptimizer<double, Matrix<double>, Vector<double>>(model,
            new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>> { LayerwiseLearningRateDecay = 0.75 });
        var (x, y) = LinearData(12, 2);
        var input = new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y
        };

        var error = Assert.Throws<InvalidOperationException>(() => optimizer.Optimize(input));
        Assert.Contains("LayerwiseLearningRateDecay", error.Message);
        Assert.Equal(original, model.GetParameters().ToArray());
    }

    [Fact]
    public void GroupedL2_ChangingVectorExemptionsChangesTheCachedPlanKey()
    {
        var options = new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            ExcludeBiasAndNormFromWeightDecay = false
        };
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        var parameters = new[] { new Tensor<double>(new[] { 2 }), new Tensor<double>(new[] { 2, 2 }) };
        var before = AiDotNet.Training.FusedParameterGroupPolicy<double>.Create(optimizer, null, 0.1, true)!;
        options.ExcludeBiasAndNormFromWeightDecay = true;
        var after = AiDotNet.Training.FusedParameterGroupPolicy<double>.Create(optimizer, null, 0.1, true)!;

        Assert.NotEqual(before.Key, after.Key);
        var original = before.Resolve(parameters)!;
        var updated = after.Resolve(parameters)!;
        Assert.Equal(0.1, original.WeightDecays[original.Assignments[0]]);
        Assert.Equal(0.0, updated.WeightDecays[updated.Assignments[0]]);
        Assert.Equal(0.1, updated.WeightDecays[updated.Assignments[1]]);
    }

    private static Vector<double> V(params double[] values) => new(values);

    private static AdamOptimizer<double, Matrix<double>, Vector<double>> Adam(double rate) =>
        new(null, new AdamOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = rate });

    private static void OnCpu(Action body)
    {
        var saved = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try { body(); }
        finally { AiDotNetEngine.Current = saved; }
    }

    [Fact]
    public void Run_EqualsTheTapeStepOnOneTensor_AndLeavesItsInputsAlone() => OnCpu(() =>
    {
        var joined = Adam(0.1);
        var tape = Adam(0.1);
        // The joined step takes the gradient as given; the direct step would clip these to norm 1.
        ((GradientBasedOptimizerOptions<double, Matrix<double>, Vector<double>>)tape.GetOptions()).EnableGradientClipping = false;
        var parameters = V(1, -2, 0.5);
        var tensor = new Tensor<double>(new[] { 1, -2, 0.5 }, new[] { 3 });
        for (int t = 1; t <= 5; t++)
        {
            var gradient = V(3 * t, -4, 0.01 * t);
            var before = parameters.ToArray();
            var next = JoinedParameterStep<double>.Run(joined, parameters, gradient);
            tape.Step(new TapeStepContext<double>(
                new[] { tensor },
                new Dictionary<Tensor<double>, Tensor<double>> { [tensor] = new Tensor<double>(gradient.ToArray(), new[] { 3 }) },
                0.0));

            Assert.Equal(before, parameters.ToArray());
            Assert.Equal(new[] { 3.0 * t, -4, 0.01 * t }, gradient.ToArray());
            Assert.Equal(tensor.ToArray(), next.ToArray());
            parameters = next;
        }
    });

    [Fact]
    public void Run_WithAnotherParameterCount_StartsOver() => OnCpu(() =>
    {
        var optimizer = Adam(0.1);
        for (int t = 0; t < 4; t++) JoinedParameterStep<double>.Run(optimizer, V(1, 2, 3), V(5, 5, 5));

        var actual = JoinedParameterStep<double>.Run(optimizer, V(1, 2), V(0.01, -0.01));
        var expected = JoinedParameterStep<double>.Run(Adam(0.1), V(1, 2), V(0.01, -0.01));

        Assert.Equal(expected.ToArray(), actual.ToArray());
    });

    [Fact]
    public void Run_AfterLoadingACheckpointOfAnotherSize_ContinuesTheCheckpoint() => OnCpu(() =>
    {
        var saved = Adam(0.1);
        for (int t = 0; t < 4; t++) JoinedParameterStep<double>.Run(saved, V(1, 2, 3), V(5, 5, 5));
        var checkpoint = saved.Serialize();
        var used = Adam(0.1);
        JoinedParameterStep<double>.Run(used, V(1, 2), V(1, 1));
        used.Deserialize(checkpoint);

        var expected = JoinedParameterStep<double>.Run(saved, V(1, 2, 3), V(0.01, -0.01, 1));
        Assert.Equal(expected.ToArray(), JoinedParameterStep<double>.Run(used, V(1, 2, 3), V(0.01, -0.01, 1)).ToArray());
    });

    [Fact]
    public void Adam8Bit_StartsOverWithTheJoinedState() => OnCpu(() =>
    {
        Adam8BitOptimizer<double, Matrix<double>, Vector<double>> Create() => new(null,
            new Adam8BitOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.1 });
        var saved = Create();
        for (int t = 0; t < 4; t++) JoinedParameterStep<double>.Run(saved, V(1, 2, 3), V(5, 5, 5));
        var restored = Create();
        restored.Deserialize(saved.Serialize());
        saved.RestartJoinedState();
        restored.RestartJoinedState();

        var expected = JoinedParameterStep<double>.Run(Create(), V(1, 2, 3), V(0.01, -0.01, 1)).ToArray();
        Assert.Equal(expected, JoinedParameterStep<double>.Run(saved, V(1, 2, 3), V(0.01, -0.01, 1)).ToArray());
        Assert.Equal(expected, JoinedParameterStep<double>.Run(restored, V(1, 2, 3), V(0.01, -0.01, 1)).ToArray());
    });

    [Fact]
    public void AdamW_AppliesItsMasksByPosition_WhenMaskParametersNamesOtherTensors() => OnCpu(() =>
    {
        AdamWOptimizer<double, Matrix<double>, Vector<double>> Create(IReadOnlyList<Tensor<double>>? named) => new(null,
            new AdamWOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.1, WeightDecay = 0.5, WeightDecayMask = V(1, 0, 1), MaskParameters = named,
            });
        var positional = JoinedParameterStep<double>.Run(Create(null), V(1, 2, 3), V(1, 1, 1));
        var named = JoinedParameterStep<double>.Run(Create(new[] { new Tensor<double>(new[] { 3 }) }), V(1, 2, 3), V(1, 1, 1));
        Assert.Equal(positional.ToArray(), named.ToArray());
    });

    private sealed class LambProbe : LAMBOptimizer<double, Matrix<double>, Vector<double>>
    {
        public LambProbe(LAMBOptimizerOptions<double, Matrix<double>, Vector<double>> options) : base(null, options) { }

        public double[] StepOn(Vector<double> parameters, Vector<double> gradient)
        {
            var model = new LinearVectorModel(parameters.Length - 1);
            model.SetParameters(parameters);
            var updated = UpdateSolution(model, gradient);
            return ((IParameterizable<double, Matrix<double>, Vector<double>>)updated).GetParameters().ToArray();
        }
    }

    private sealed class LarsProbe : LARSOptimizer<double, Matrix<double>, Vector<double>>
    {
        public LarsProbe(LARSOptimizerOptions<double, Matrix<double>, Vector<double>> options) : base(null, options) { }

        public double[] StepOn(Vector<double> parameters, Vector<double> gradient)
        {
            var model = new LinearVectorModel(parameters.Length - 1);
            model.SetParameters(parameters);
            var updated = UpdateSolution(model, gradient);
            return ((IParameterizable<double, Matrix<double>, Vector<double>>)updated).GetParameters().ToArray();
        }
    }

    /// <summary>
    /// LAMB's first step has the update sign(g), so a layer moves by rate * |layer| / |sign(g)|, and an exempt layer
    /// by the rate alone.
    /// </summary>
    [Fact]
    public void Lamb_TrustRatioIsPerConfiguredLayer() => OnCpu(() =>
    {
        var probe = new LambProbe(new LAMBOptimizerOptions<double, Matrix<double>, Vector<double>>
        {
            InitialLearningRate = 0.1,
            WeightDecay = 0.0,
            UseBiasCorrection = true,
            Epsilon = 1e-12,
            LayerBoundaries = new[] { 2, 3, 4 },
            SkipTrustRatioLayers = new[] { 2 },
        });

        var updated = probe.StepOn(V(3, 4, 2, 7), V(1, -1, 1, 1));

        double first = 0.1 * 5.0 / Math.Sqrt(2.0);
        Assert.Equal(3.0 - first, updated[0], 9);
        Assert.Equal(4.0 + first, updated[1], 9);
        Assert.Equal(2.0 - (0.1 * 2.0), updated[2], 9);
        Assert.Equal(7.0 - 0.1, updated[3], 9);
    });

    /// <summary>v = momentum * v + rate * g; the step is momentum * v + rate * g with Nesterov, else v.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Lars_NesterovAndExemptLayers(bool nesterov) => OnCpu(() =>
    {
        var probe = new LarsProbe(new LARSOptimizerOptions<double, Matrix<double>, Vector<double>>
        {
            InitialLearningRate = 0.1,
            Momentum = 0.9,
            WeightDecay = 0.0,
            UseNesterov = nesterov,
            LayerBoundaries = new[] { 2 },
            SkipLARSLayers = new[] { 0 },
        });

        var once = probe.StepOn(V(1, 2), V(1, -2));
        var twice = probe.StepOn(new Vector<double>(once), V(1, -2));

        double firstStep = nesterov ? 0.19 : 0.1;
        double secondStep = nesterov ? (0.9 * 0.19) + 0.1 : 0.19;
        Assert.Equal(1.0 - firstStep, once[0], 9);
        Assert.Equal(2.0 + (2 * firstStep), once[1], 9);
        Assert.Equal(once[0] - secondStep, twice[0], 9);
        Assert.Equal(once[1] + (2 * secondStep), twice[1], 9);
    });

    private static (Matrix<double> X, Vector<double> Y) LinearData(int rows, int columns)
    {
        var x = new Matrix<double>(rows, columns);
        var y = new Vector<double>(rows);
        for (int r = 0; r < rows; r++)
        {
            y[r] = 0.5;
            for (int c = 0; c < columns; c++)
            {
                x[r, c] = Math.Sin((r + 1) * (c + 1) * 0.7);
                y[r] += (c + 1) * x[r, c];
            }
        }

        return (x, y);
    }

    private static GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>> Create(string name, LinearVectorModel model)
    {
        GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>> optimizer = name switch
        {
            "Adam" => new AdamOptimizer<double, Matrix<double>, Vector<double>>(model),
            "AdamW" => new AdamWOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Adam8Bit" => new Adam8BitOptimizer<double, Matrix<double>, Vector<double>>(model),
            "AMSGrad" => new AMSGradOptimizer<double, Matrix<double>, Vector<double>>(model),
            "ASGD" => new ASGDOptimizer<double, Matrix<double>, Vector<double>>(model),
            "AdaDelta" => new AdaDeltaOptimizer<double, Matrix<double>, Vector<double>>(model),
            "AdaMax" => new AdaMaxOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Adafactor" => new AdafactorOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Adagrad" => new AdagradOptimizer<double, Matrix<double>, Vector<double>>(model),
            "FTRL" => new FTRLOptimizer<double, Matrix<double>, Vector<double>>(model),
            "LAMB" => new LAMBOptimizer<double, Matrix<double>, Vector<double>>(model),
            "LARS" => new LARSOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Lion" => new LionOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Momentum" => new MomentumOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Muon" => new MuonOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Nadam" => new NadamOptimizer<double, Matrix<double>, Vector<double>>(model),
            "NAG" => new NesterovAcceleratedGradientOptimizer<double, Matrix<double>, Vector<double>>(model),
            "PGD" => new ProximalGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(model),
            "RAdam" => new RAdamOptimizer<double, Matrix<double>, Vector<double>>(model),
            "RMSProp" => new RootMeanSquarePropagationOptimizer<double, Matrix<double>, Vector<double>>(model),
            "Rprop" => new RpropOptimizer<double, Matrix<double>, Vector<double>>(model),
            "SGD" => new StochasticGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(model),
            "GD" => new GradientDescentOptimizer<double, Matrix<double>, Vector<double>>(model),
            "MiniBatch" => new MiniBatchGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(model),
            "ScheduleFree" => new ScheduleFreeAdamWOptimizer<double, Matrix<double>, Vector<double>>(model),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
        };
        ((OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>)optimizer.GetOptions()).MaxIterations = 5;
        return optimizer;
    }

    [Theory]
    [InlineData("Adam")]
    [InlineData("AdamW")]
    [InlineData("Adam8Bit")]
    [InlineData("AMSGrad")]
    [InlineData("ASGD")]
    [InlineData("AdaDelta")]
    [InlineData("AdaMax")]
    [InlineData("Adafactor")]
    [InlineData("Adagrad")]
    [InlineData("FTRL")]
    [InlineData("LAMB")]
    [InlineData("LARS")]
    [InlineData("Lion")]
    [InlineData("Momentum")]
    [InlineData("Muon")]
    [InlineData("Nadam")]
    [InlineData("NAG")]
    [InlineData("PGD")]
    [InlineData("RAdam")]
    [InlineData("RMSProp")]
    [InlineData("Rprop")]
    [InlineData("SGD")]
    [InlineData("GD")]
    [InlineData("MiniBatch")]
    [InlineData("ScheduleFree")]
    public async Task Builder_TrainsAVectorModelThroughTheTapeStep(string name)
    {
        var (x, y) = LinearData(60, 3);
        var model = new LinearVectorModel(3);
        var optimizer = Create(name, model);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .BuildAsync();

        Assert.True(optimizer.TapeStepCount > 0, $"{name} took no tape step.");
        Assert.All(result.Predict(x).ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    /// <summary>A meta-learner given an inner and an outer optimizer takes both kinds of step through them.</summary>
    [Fact]
    public async Task Builder_MetaTrainsThroughTheTapeStepOfBothOptimizers()
    {
        var tasks = new List<MetaLearningTask<double, Matrix<double>, Vector<double>>>();
        for (int t = 0; t < 2; t++)
        {
            var (supportX, supportY) = LinearData(12, 3);
            var (queryX, queryY) = LinearData(20, 3);
            tasks.Add(new MetaLearningTask<double, Matrix<double>, Vector<double>>
            {
                SupportSetX = supportX,
                SupportSetY = supportY,
                QuerySetX = queryX,
                QuerySetY = queryY,
            });
        }

        var model = new LinearVectorModel(3);
        var start = model.GetParameters();
        var inner = Adam(0.01);
        var outer = Adam(0.1);
        var learner = new MAMLAlgorithm<double, Matrix<double>, Vector<double>>(
            new MAMLOptions<double, Matrix<double>, Vector<double>>(model)
            {
                UseFirstOrder = true,
                AdaptationSteps = 3,
                MetaBatchSize = 2,
                NumMetaIterations = 20,
                InnerOptimizer = inner,
                MetaOptimizer = outer,
                DataLoader = new TestEpisodicDataLoader<double, Matrix<double>, Vector<double>>(tasks, 2, 6, 10, 2),
            });

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureMetaLearning(learner)
            .BuildAsync();

        Assert.Equal(20, outer.TapeStepCount);
        Assert.True(inner.TapeStepCount >= 20 * 2 * 3, $"the inner optimizer took {inner.TapeStepCount} steps");
        var (x, y) = LinearData(20, 3);
        var untrained = new LinearVectorModel(3);
        untrained.SetParameters(start);
        double Error(Vector<double> predictions) => predictions.Select((value, r) => Math.Pow(value - y[r], 2)).Sum();
        Assert.True(Error(result.Predict(x)) < 0.5 * Error(untrained.Predict(x)));
    }

    /// <summary>
    /// Two ranks with different data train through the builder: the wrapped optimizer steps on the averaged gradient,
    /// so both ranks end with the same parameters, whether each rank updates all of them or only its shard.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsShardedRanksThroughTheTapeStep()
    {
        var replicated = await TrainTwoRanks(DistributedStrategy.DDP);
        var sharded = await TrainTwoRanks(DistributedStrategy.ZeRO2);

        for (int i = 0; i < replicated.Length; i++) Assert.Equal(replicated[i], sharded[i], 12);
    }

    private static async Task<double[]> TrainTwoRanks(DistributedStrategy strategy)
    {
        string group = Guid.NewGuid().ToString("N");
        var predictions = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
        {
            var (x, y) = LinearData(60, 3);
            for (int r = 0; r < y.Length; r++) y[r] *= rank + 1;
            var (probe, _) = LinearData(10, 3);
            var model = new LinearVectorModel(3);
            // Momentum rather than Adam: Adam's first step hides the size of the gradient.
            var optimizer = new MomentumOptimizer<double, Matrix<double>, Vector<double>>(model,
                new MomentumOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.05 });
            var backend = new InMemoryCommunicationBackend<double>(rank, 2, group);
            backend.Initialize();
            try
            {
                var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(optimizer)
                    .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
                    .ConfigureDistributedTraining(backend, strategy)
                    .BuildAsync();
                Assert.True(optimizer.TapeStepCount > 0, $"{strategy}: rank {rank} took no tape step.");
                var trained = result.Predict(probe).ToArray();
                Assert.NotEqual(new LinearVectorModel(3).Predict(probe).ToArray(), trained);
                return trained;
            }
            finally
            {
                backend.Shutdown();
            }
        })));

        for (int i = 0; i < predictions[0].Length; i++) Assert.Equal(predictions[0][i], predictions[1][i], 12);
        return predictions[0];
    }

    /// <summary>
    /// A reset solver starts over: its next step is a new instance's first step. These kept their curvature, directions
    /// or duals across a reset.
    /// </summary>
    [Theory]
    [InlineData("ADMM")]
    [InlineData("BFGS")]
    [InlineData("ConjugateGradient")]
    [InlineData("CoordinateDescent")]
    [InlineData("DFP")]
    public void Reset_ClearsWhatASolverRemembers(string name) => OnCpu(() =>
    {
        static GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>> New(string solver) => solver switch
        {
            "ADMM" => new ADMMOptimizer<double, Matrix<double>, Vector<double>>(null),
            "BFGS" => new BFGSOptimizer<double, Matrix<double>, Vector<double>>(null),
            "ConjugateGradient" => new ConjugateGradientOptimizer<double, Matrix<double>, Vector<double>>(null),
            "CoordinateDescent" => new CoordinateDescentOptimizer<double, Matrix<double>, Vector<double>>(null),
            "DFP" => new DFPOptimizer<double, Matrix<double>, Vector<double>>(null),
            _ => throw new ArgumentOutOfRangeException(nameof(solver), solver, null),
        };
        // The gradient of 0.5 * (x0^2 + 4 x1^2 + 9 x2^2).
        static Vector<double> Gradient(Vector<double> p) => V(p[0], 4 * p[1], 9 * p[2]);
        static void Train(GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>> optimizer)
        {
            var p = V(1.0, -2.0, 0.5);
            for (int i = 0; i < 3; i++) p = optimizer.StepJoined(p, Gradient(p));
        }

        // Conjugate gradient restarts from steepest descent where its conjugate direction points uphill, which it does at
        // the other start after these steps: a restarted step equals a first one whether or not the solver was reset.
        var start = name == "ConjugateGradient" ? V(0.3, -0.7, 0.1) : V(-0.3, 0.7, 1.1);
        var first = New(name).StepJoined(start, Gradient(start)).ToArray();
        var used = New(name);
        Train(used);
        var reset = New(name);
        Train(reset);

        reset.Reset();

        Assert.Equal(first, reset.StepJoined(start, Gradient(start)).ToArray());
        // Control: without the reset the earlier steps do change this one.
        Assert.NotEqual(first, used.StepJoined(start, Gradient(start)).ToArray());
    });

    /// <summary>
    /// Newton's method and Levenberg-Marquardt need more than a gradient. Optimize gives them the training data, so
    /// through the builder they solve a linear fit, on a model with one parameter vector and on a neural network.
    /// </summary>
    [Theory]
    [InlineData("Newton", false)]
    [InlineData("Newton", true)]
    [InlineData("LevenbergMarquardt", false)]
    [InlineData("LevenbergMarquardt", true)]
    public async Task Builder_TrainsWithTheSecondOrderSolvers(string name, bool network)
    {
        var (x, y) = LinearData(60, 3);
        double[] predictions;
        if (network)
        {
            var input = new Tensor<double>(new[] { 60, 3 });
            var target = new Tensor<double>(new[] { 60, 1 });
            for (int r = 0; r < 60; r++)
            {
                target[r, 0] = y[r];
                for (int c = 0; c < 3; c++) input[r, c] = x[r, c];
            }

            var model = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1,
                layers: new List<ILayer<double>>
                {
                    new DenseLayer<double>(1, (IActivationFunction<double>)new AiDotNet.ActivationFunctions.IdentityActivation<double>()),
                }));
            model.Predict(input);
            var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(SecondOrder<Tensor<double>, Tensor<double>>(name, model))
                .ConfigureDataLoader(DataLoaders.FromTensors(input, target))
                .BuildAsync();
            predictions = result.Predict(input).ToArray();
        }
        else
        {
            var model = new LinearVectorModel(3);
            var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(SecondOrder<Matrix<double>, Vector<double>>(name, model))
                .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
                .BuildAsync();
            predictions = result.Predict(x).ToArray();
        }

        for (int r = 0; r < predictions.Length; r++)
            Assert.True(Math.Abs(predictions[r] - y[r]) < 1e-3, $"{name}: row {r} predicts {predictions[r]:R}, target {y[r]:R}.");
    }

    private static IOptimizer<double, TInput, TOutput> SecondOrder<TInput, TOutput>(
        string name, IFullModel<double, TInput, TOutput> model) => name == "Newton"
        ? new NewtonMethodOptimizer<double, TInput, TOutput>(model, new NewtonMethodOptimizerOptions<double, TInput, TOutput>
        {
            InitialLearningRate = 1.0,
            UseAdaptiveLearningRate = false,
            MaxIterations = 30,
            // A vector model otherwise trains with the options' default L2 penalty, whose optimum is not the exact fit.
            Regularization = new AiDotNet.Regularization.NoRegularization<double, TInput, TOutput>(),
        })
        : new LevenbergMarquardtOptimizer<double, TInput, TOutput>(model, new LevenbergMarquardtOptimizerOptions<double, TInput, TOutput>
        {
            InitialDampingFactor = 0.001,
            MaxIterations = 6,
        });

    /// <summary>Exposes the gradient and Hessian Newton's method solves with.</summary>
    private sealed class NewtonProbe : NewtonMethodOptimizer<double, Matrix<double>, Vector<double>>
    {
        public NewtonProbe(IFullModel<double, Matrix<double>, Vector<double>> model, IRegularization<double, Matrix<double>, Vector<double>>? regularization)
            : base(model, ProbeOptions(regularization)) { }

        private static NewtonMethodOptimizerOptions<double, Matrix<double>, Vector<double>> ProbeOptions(
            IRegularization<double, Matrix<double>, Vector<double>>? regularization)
        {
            var options = new NewtonMethodOptimizerOptions<double, Matrix<double>, Vector<double>> { EnableGradientClipping = false };
            if (regularization is not null) options.Regularization = regularization;
            return options;
        }

        public Vector<double> Gradient(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, Vector<double> y) =>
            CalculateGradient(model, x, y);

        public Matrix<double> Hessian(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, Vector<double> y) =>
            ComputeHessianEfficiently(model, new OptimizationInputData<double, Matrix<double>, Vector<double>> { XTrain = x, YTrain = y });
    }

    [Fact]
    public void Newton_SolvesAPenalizedQuadraticInOneStep_WhenThePenaltyOutweighsAFeature()
    {
        // The second feature is a thousand times smaller, so the default L2 penalty is nearly all of its curvature. With
        // the loss's curvature alone the step in that direction overshot by their ratio.
        var (x, y) = LinearData(60, 2);
        for (int r = 0; r < 60; r++) x[r, 1] *= 1e-3;
        var model = new LinearVectorModel(2);
        var newton = new NewtonProbe(model, regularization: null);

        var step = AiDotNet.Helpers.MatrixSolutionHelper.SolveLinearSystem(
            newton.Hessian(model, x, y), newton.Gradient(model, x, y), MatrixDecompositionType.Lu);
        var solved = model.WithParameters(model.GetParameters().Subtract(step));

        foreach (double slope in newton.Gradient(solved, x, y)) Assert.True(Math.Abs(slope) < 1e-6, $"gradient {slope:R} after one step");
    }

    [Fact]
    public void Newton_AddsNoCurvatureForAnL1Penalty()
    {
        var (x, y) = LinearData(60, 2);
        var model = new LinearVectorModel(2).WithParameters(V(0.0, -0.4, 0.2));
        var plain = new NewtonProbe(model, new AiDotNet.Regularization.NoRegularization<double, Matrix<double>, Vector<double>>());
        var penalized = new NewtonProbe(model, new AiDotNet.Regularization.L1Regularization<double, Matrix<double>, Vector<double>>(
            new AiDotNet.Models.RegularizationOptions { Type = RegularizationType.L1, Strength = 0.5 }));

        var expected = plain.Hessian(model, x, y);
        var actual = penalized.Hessian(model, x, y);
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++) Assert.Equal(expected[i, j], actual[i, j], 9);
        }
    }

    [Theory]
    [InlineData("network")]
    [InlineData("perceptron")]
    [InlineData("nlinear")]
    public async Task Builder_TrainsModelsWithTheirOwnOptimizerThroughTheTapeStep(string name)
    {
        var (x, y) = LinearData(60, name == "nlinear" ? 1 : 3);
        var optimizers = new List<AdamOptimizer<double, Matrix<double>, Vector<double>>>();
        AdamOptimizer<double, Matrix<double>, Vector<double>> NewOptimizer()
        {
            var optimizer = Adam(0.01);
            optimizers.Add(optimizer);
            return optimizer;
        }

        IFullModel<double, Matrix<double>, Vector<double>> model = name switch
        {
            "network" => new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 3, 8, 1 },
                Epochs = 5,
                OptimizerFactory = _ => NewOptimizer(),
            }),
            "perceptron" => new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 3, 8, 1 },
                MaxEpochs = 5,
                Optimizer = NewOptimizer(),
            }),
            _ => new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 8, Epochs = 5, Seed = 1 }, NewOptimizer()),
        };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .BuildAsync();

        Assert.Contains(optimizers, optimizer => optimizer.TapeStepCount > 0);
        Assert.All(result.Predict(x).ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    /// <summary>A linear classifier that is not a neural network: logits = x * W, W joined row by row.</summary>
    private sealed class LinearStudent : SimpleMockModel, IFullModel<double, Tensor<double>, Tensor<double>>,
        IParameterizable<double, Tensor<double>, Tensor<double>>,
        IGradientComputable<double, Tensor<double>, Tensor<double>>
    {
        private readonly int _inputs, _classes;

        public LinearStudent(int inputs, int classes) : base(inputs * classes)
        {
            _inputs = inputs;
            _classes = classes;
        }

        private Tensor<double> Weights() => new(GetParameters().ToArray(), new[] { _inputs, _classes });

        public new Tensor<double> Predict(Tensor<double> input)
        {
            var rows = input.Rank == 1 ? input.Reshape(new[] { 1, _inputs }) : input;
            return AiDotNetEngine.Current.TensorMatMul(rows, Weights());
        }

        public new Vector<double> ComputeGradients(
            Tensor<double> input, Tensor<double> target, ILossFunction<double>? lossFunction = null)
        {
            var loss = lossFunction as LossFunctionBase<double>
                ?? throw new ArgumentException("A tape loss is required.", nameof(lossFunction));
            var weights = Weights();
            using var tape = new GradientTape<double>();
            var value = loss.ComputeTapeLoss(AiDotNetEngine.Current.TensorMatMul(input, weights), target);
            return new Vector<double>(tape.ComputeGradients(value, new[] { weights })[weights].ToArray());
        }

        public new IFullModel<double, Tensor<double>, Tensor<double>> WithParameters(Vector<double> parameters)
        {
            var copy = new LinearStudent(_inputs, _classes);
            copy.SetParameters(parameters);
            return copy;
        }

        public new IFullModel<double, Tensor<double>, Tensor<double>> DeepCopy() => WithParameters(GetParameters());

        public new IFullModel<double, Tensor<double>, Tensor<double>> Clone() => DeepCopy();
    }

    /// <summary>
    /// Distillation keeps every step of a student that is not a neural network. The builder used to drop the model each
    /// step returned, so such a student never changed.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_DistillsIntoAStudentThatIsNotANeuralNetwork(bool streaming)
    {
        const int inputs = 4, classes = 3, rows = 24;
        var x = new Tensor<double>(new[] { rows, inputs });
        var y = new Tensor<double>(new[] { rows, classes });
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < inputs; c++) x[r, c] = Math.Sin((r * inputs + c) * 0.7);
            y[r, r % classes] = 1.0;
        }

        var teacher = new LinearStudent(inputs, classes);
        teacher.SetParameters(new Vector<double>(
            Enumerable.Range(0, inputs * classes).Select(i => 2 * Math.Cos(1.3 * i)).ToArray()));
        var student = new LinearStudent(inputs, classes);
        var strategy = DistillationStrategyFactory<double>.CreateResponseBasedStrategy(2.0, 0.0);
        double Distance(Func<Tensor<double>, Tensor<double>> predict)
        {
            Tensor<double> actual = predict(x), expected = teacher.Predict(x);
            var actualRows = new Matrix<double>(rows, classes);
            var expectedRows = new Matrix<double>(rows, classes);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < classes; c++)
                {
                    actualRows[r, c] = actual[r, c];
                    expectedRows[r, c] = expected[r, c];
                }
            return strategy.ComputeLoss(actualRows, expectedRows, null);
        }

        double before = Distance(student.Predict);
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05, MaxIterations = 20 });
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(optimizer)
            .ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>>
            {
                TeacherForward = teacher.Predict,
                Temperature = 2.0,
                Alpha = 0.0,
                BatchSize = 8,
                Epochs = 20,
            });
        if (streaming)
        {
            Tensor<double> Row(Tensor<double> table, int row)
                => new(Enumerable.Range(0, table.Shape[1]).Select(c => table[row, c]).ToArray(), new[] { table.Shape[1] });
            await builder.ConfigureDataLoader(new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                sampleCount: rows,
                sampleReader: (index, _) => Task.FromResult((Row(x, index), Row(y, index))),
                batchSize: 8,
                prefetchCount: 1,
                numWorkers: 1)).BuildAsync();
        }
        else
        {
            await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
        }

        Assert.True(optimizer.TapeStepCount > 0, "Distillation took no optimizer step.");
        double after = Distance(student.Predict);
        Assert.True(after < before * 0.5, $"The student did not move toward the teacher: {before:R} before, {after:R} after.");
    }

    private sealed class SgdProbe : StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public SgdProbe(IFullModel<float, Tensor<float>, Tensor<float>> model)
            : base(model, new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>()) { }

        public float[] GradientOf(IFullModel<float, Tensor<float>, Tensor<float>> model, Tensor<float> x, Tensor<float> y)
            => CalculateGradient(model, x, y).ToArray();
    }

    /// <summary>
    /// With mixed precision on, the gradient an optimizer computes is the one it steps on. It used to be multiplied by
    /// the loss scale (65536), and nothing divided it again before the step.
    /// </summary>
    [Fact]
    public void MixedPrecision_LeavesTheComputedGradientUnscaled() => OnCpu(() =>
    {
        var network = new NeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1,
            layers: new List<ILayer<float>> { new DenseLayer<float>(1) }));
        var x = new Tensor<float>(new[] { 1f, 2f, 3f, -1f, 0.5f, 2f }, new[] { 2, 3 });
        var y = new Tensor<float>(new[] { 1f, -1f }, new[] { 2, 1 });
        network.Predict(x);

        var plain = new SgdProbe(network);
        var mixed = new SgdProbe(network);
        mixed.EnableMixedPrecision();

        float[] expected = plain.GradientOf(network, x, y);
        Assert.Contains(expected, value => value != 0f);
        Assert.Equal(expected, mixed.GradientOf(network, x, y));
    });
}
