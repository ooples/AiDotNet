using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using Model = AiDotNet.Interfaces.IFullModel<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A cross-validated network is scored on rows that its weights never saw: every fold trains a copy of the untrained
/// network, and the network that the build returns keeps the weights of the final training.
/// </summary>
/// <remarks>
/// Every fold used to go on training the network the optimizer was built for, and a build cross-validated the network
/// after its final training, so the scored rows had already been learned.
/// </remarks>
public class CrossValidationOfNetworksTests
{
    private const int Rows = 60;
    private const int Features = 4;
    private const int Folds = 5;

    /// <summary>Labels of -1 and 1 drawn at random have variance 1, so no honest model gets an error below that.</summary>
    private const double BestHonestError = 1.0;

    private static (Tensor<double> X, Tensor<double> Y) RandomLabels()
    {
        var random = new Random(3);
        var x = new Tensor<double>(new[] { Rows, Features });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            for (int j = 0; j < Features; j++) x[i, j] = (2 * random.NextDouble()) - 1;
            y[i, 0] = random.Next(2) == 0 ? -1 : 1;
        }

        return (x, y);
    }

    private static FeedForwardNeuralNetwork<double> Network()
    {
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Features, outputSize: 1,
            layers: new List<ILayer<double>>
            {
                new InputLayer<double>(Features),
                new DenseLayer<double>(64, activationFunction: new TanhActivation<double>()),
                new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
            })
        { RandomSeed = 5 });
        network.Predict(RandomLabels().X);
        return network;
    }

    private static AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> Options(int epochs = 400) => new()
    {
        InitialLearningRate = 0.01, MaxIterations = epochs, BatchSize = Rows, UseEarlyStopping = false, Tolerance = 0,
    };

    private static KFoldCrossValidator<double, Tensor<double>, Tensor<double>> KFold(int folds = Folds)
        => new(new CrossValidationOptions { NumberOfFolds = folds, ShuffleData = false });

    private static double[] Weights(Model model)
        => ((IParameterizable<double, Tensor<double>, Tensor<double>>)model).GetParameters().ToArray();

    private static void AssertSameWeights(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        Assert.True(expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max() <= tolerance, "The weights differ.");
    }

    private static double HeldOutError(CrossValidationResult<double, Tensor<double>, Tensor<double>> result)
        => result.FoldResults.Average(fold => fold.ValidationErrors.MSE);

    [Fact(Timeout = 300000)]
    public async Task RandomLabels_GetNoGoodScore()
    {
        await Task.Yield();
        var (x, y) = RandomLabels();
        var network = Network();
        var result = KFold().Validate(network, x, y, new Adam(network, Options()));
        Assert.True(HeldOutError(result) > 0.9 * BestHonestError, $"Held-out error {HeldOutError(result)}.");
    }

    [Fact(Timeout = 300000)]
    public async Task RandomLabels_GetNoGoodScore_InABuild()
    {
        var (x, y) = RandomLabels();
        var network = Network();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new Adam(network, Options()))
            .ConfigureCrossValidation(KFold())
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();
        var folds = result.CrossValidationResult ?? throw new InvalidOperationException("Cross-validation did not run.");
        Assert.True(HeldOutError(folds) > 0.9 * BestHonestError, $"Held-out error {HeldOutError(folds)}.");
    }

    /// <summary>Each fold ends with the weights of an untrained copy that was trained on that fold alone.</summary>
    [Fact(Timeout = 300000)]
    public async Task EveryFold_EqualsATrainingOfItsOwn()
    {
        await Task.Yield();
        var (x, y) = RandomLabels();
        var network = Network();
        double[] start = Weights(network);
        var result = KFold(3).Validate(network, x, y, new Adam(network, Options(epochs: 20)));

        AssertSameWeights(start, Weights(network), tolerance: 0);
        foreach (var fold in result.FoldResults)
        {
            int[] rows = fold.TrainingIndices ?? throw new InvalidOperationException("The fold reports no rows.");
            int training = rows.Length - Math.Max(1, rows.Length / 6);
            var (trainX, trainY) = (Pick(x, rows.Take(training)), Pick(y, rows.Take(training)));
            var (stopX, stopY) = (Pick(x, rows.Skip(training)), Pick(y, rows.Skip(training)));
            var copy = (Model)network.DeepCopy();
            var alone = new Adam(copy, Options(epochs: 20)).Optimize(
                new OptimizationInputData<double, Tensor<double>, Tensor<double>>
                {
                    XTrain = trainX, YTrain = trainY, XValidation = stopX, YValidation = stopY, XTest = stopX, YTest = stopY,
                });
            AssertSameWeights(
                Weights(alone.BestSolution ?? copy),
                Weights(fold.Model ?? throw new InvalidOperationException("The fold reports no model.")), tolerance: 1e-9);
        }
    }

    /// <summary>
    /// The folds start from the network as it was configured, and leave the returned one as the final training left it.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ABuild_KeepsTheFinalTraining(bool configureOptimizer)
    {
        var (x, y) = RandomLabels();
        var network = Network();
        double[] start = Weights(network);
        double[] final = Array.Empty<double>();
        var validator = new Recorder(KFold(3), () => final = Weights(network));
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureCrossValidation(validator)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y));
        if (configureOptimizer) builder.ConfigureOptimizer(new Adam(network, Options(epochs: 20)));
        else network.SetBaseTrainOptimizer(new Adam(network, Options(epochs: 20)));

        var result = await builder.BuildAsync();

        Assert.NotNull(result.CrossValidationResult);
        AssertSameWeights(start, validator.Start, tolerance: 0);
        Assert.NotEqual(start, final);
        AssertSameWeights(final, Weights(network), tolerance: 0);
        var returned = result.Model ?? throw new InvalidOperationException("The build returned no model.");
        AssertSameWeights(final, Weights(returned), tolerance: 0);
    }

    /// <summary>A fold used to be judged on the history of the folds before it, and stopped in its first epoch.</summary>
    [Fact(Timeout = 300000)]
    public async Task EarlyStopping_JudgesEveryFoldOnItsOwnEpochs()
    {
        await Task.Yield();
        const int patience = 5;
        var (x, y) = RandomLabels();
        var network = Network();
        var options = Options(epochs: 20);
        options.UseEarlyStopping = true;
        options.EarlyStoppingPatience = patience;
        var optimizer = new Adam(network, options);
        var epochsOfFold = new List<int>();
        optimizer.SetEpochProgressCallback((epoch, _) =>
        {
            if (epoch == 0) epochsOfFold.Add(0);
            epochsOfFold[epochsOfFold.Count - 1]++;
            return true;
        });

        KFold(3).Validate(network, x, y, optimizer);

        Assert.Equal(3, epochsOfFold.Count);
        Assert.All(epochsOfFold, epochs => Assert.True(epochs >= patience, $"A fold trained {epochs} epochs."));
    }

    /// <summary>Its optimizer used to get no validation rows, which every optimizer that checks its input refuses.</summary>
    [Fact(Timeout = 300000)]
    public async Task NestedFolds_AreTrainedAndGetNoGoodScore()
    {
        await Task.Yield();
        var (x, y) = RandomLabels();
        var network = Network();
        double[] start = Weights(network);
        var nested = new NestedCrossValidator<double, Tensor<double>, Tensor<double>>(
            KFold(3), KFold(2),
            inner => inner.FoldResults[0].Model ?? throw new InvalidOperationException("The fold reports no model."));
        var result = nested.Validate(network, x, y, new Adam(network, Options()));
        Assert.Equal(3, result.FoldResults.Count);
        Assert.True(HeldOutError(result) > 0.9 * BestHonestError, $"Held-out error {HeldOutError(result)}.");
        AssertSameWeights(start, Weights(network), tolerance: 0);
    }

    private static Tensor<double> Pick(Tensor<double> source, IEnumerable<int> rows)
    {
        int[] picked = rows.ToArray();
        int columns = source.Shape[1];
        var result = new Tensor<double>(new[] { picked.Length, columns });
        for (int i = 0; i < picked.Length; i++)
        {
            for (int j = 0; j < columns; j++) result[i, j] = source[picked[i], j];
        }

        return result;
    }

    /// <summary>Records the weights that the folds start from, just before they are trained.</summary>
    private sealed class Recorder : ICrossValidator<double, Tensor<double>, Tensor<double>>
    {
        private readonly ICrossValidator<double, Tensor<double>, Tensor<double>> _folds;
        private readonly Action _starting;

        public Recorder(ICrossValidator<double, Tensor<double>, Tensor<double>> folds, Action starting)
        {
            _folds = folds;
            _starting = starting;
        }

        public double[] Start { get; private set; } = Array.Empty<double>();

        public CrossValidationResult<double, Tensor<double>, Tensor<double>> Validate(
            Model model, Tensor<double> X, Tensor<double> y,
            IOptimizer<double, Tensor<double>, Tensor<double>> optimizer,
            AiDotNet.Models.Inputs.TrainingRowData<double, Tensor<double>, Tensor<double>>? rowData = null)
        {
            _starting();
            Start = Weights(model);
            return _folds.Validate(model, X, y, optimizer, rowData);
        }
    }
}
