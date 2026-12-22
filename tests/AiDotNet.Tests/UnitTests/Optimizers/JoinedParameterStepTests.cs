using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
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
}
