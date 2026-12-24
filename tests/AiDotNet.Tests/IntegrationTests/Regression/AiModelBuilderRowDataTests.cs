using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// Sample weights and other per-row data given with the training data: they follow their rows through the split and
/// the preprocessing to the model, and are never dropped silently.
/// </summary>
[Collection("NonParallelIntegration")]
public class AiModelBuilderRowDataTests
{
    private const int Rows = 40;

    /// <summary>Records what the build hands to a model that can use every setting.</summary>
    private sealed class RecordingModel : RidgeRegression<double>, IRowDataModel<double, Matrix<double>, Vector<double>>
    {
        public Matrix<double> Features { get; private set; } = new Matrix<double>(0, 0);

        public RowData Received { get; private set; } = new();

        public void Train(Matrix<double> x, Vector<double> y, RowData rowData)
        {
            Features = x;
            Received = rowData;
            Train(x, y);
        }
    }

    /// <summary>The first feature is the row number, so every row can be recognized after the split.</summary>
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = i;
            x[i, 1] = Math.Sin(i);
            y[i] = 0.1 * i * i - 3.0 * x[i, 1];
        }

        return (x, y);
    }

    private static Vector<double> WeightsFor(Matrix<double> x)
        => new(Enumerable.Range(0, x.Rows).Select(i => 1.0 + (int)x[i, 0] % 5).ToArray());

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder(
        IFullModel<double, Matrix<double>, Vector<double>> model)
        => new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(model);

    [Fact]
    public async Task Weights_ReachTheModel_WithTheirRows()
    {
        var (x, y) = Data();
        var split = DataSplitter.Split<double, Matrix<double>, Vector<double>>(x, y);
        var own = new RidgeRegression<double>();
        own.Train(split.XTrain, split.yTrain, WeightsFor(split.XTrain));
        var unweighted = new RidgeRegression<double>();
        unweighted.Train(split.XTrain, split.yTrain);

        var result = await Builder(new RidgeRegression<double>())
            .BuildAsync(x, y, new RowData { SampleWeights = WeightsFor(x) });

        var expected = own.Predict(x);
        var predicted = result.Predict(x);
        for (int i = 0; i < Rows; i++) Assert.Equal(expected[i], predicted[i], 10);
        Assert.True(Math.Abs(unweighted.Predict(x)[0] - predicted[0]) > 1e-3, "The weights made no difference.");
    }

    [Fact]
    public void Build_AndALoader_GiveTheSameFit()
    {
        var (x, y) = Data();
        var rowData = new RowData { SampleWeights = WeightsFor(x) };

        var direct = Builder(new RidgeRegression<double>()).Build(x, y, rowData);
        var loaded = Builder(new RidgeRegression<double>())
            .ConfigureDataLoader(new StatefulDataLoader<double, Matrix<double>, Vector<double>>(
                new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, y, rowData)))
            .BuildAsync().GetAwaiter().GetResult();

        Assert.Equal(direct.Predict(x).ToArray(), loaded.Predict(x).ToArray());
    }

    [Fact]
    public async Task EverySetting_FollowsItsRow_AndAGivenValidationSetReplacesTheHeldOutOne()
    {
        var (x, y) = Data();
        var split = DataSplitter.Split<double, Matrix<double>, Vector<double>>(x, y);
        double[] ids = Enumerable.Range(0, Rows).Select(i => (double)i).ToArray();
        var validationX = new Matrix<double>(3, 2);
        for (int i = 0; i < 3; i++) validationX[i, 0] = 100.0 + i;
        var given = new RowData
        {
            SampleWeights = new Vector<double>(ids.Select(i => i + 1.0).ToArray()),
            InitialScores = x,
            LabelLowerBounds = new Vector<double>(ids),
            LabelUpperBounds = new Vector<double>(ids),
            ValidationFeatures = validationX,
            ValidationLabels = new Vector<double>(new[] { 1.0, 2.0, 3.0 }),
            ValidationRowData = new RowData { SampleWeights = new Vector<double>(new[] { 4.0, 5.0, 6.0 }) },
        };
        var model = new RecordingModel();

        await Builder(model).BuildAsync(x, y, given);

        int[] rows = Enumerable.Range(0, model.Features.Rows).Select(i => (int)model.Features[i, 0]).ToArray();
        Assert.Equal(split.XTrain.Rows + split.XVal.Rows, rows.Length);
        Assert.Equal(rows.Select(r => r + 1.0), model.Received.SampleWeights);
        Assert.Equal(rows.Select(r => (double)r), model.Received.LabelLowerBounds);
        Assert.Equal(rows.Select(r => (double)r), model.Received.LabelUpperBounds);
        var scores = model.Received.InitialScores ?? throw new InvalidOperationException("Starting scores were dropped.");
        Assert.Equal(rows.Select(r => x[r, 1]), Enumerable.Range(0, rows.Length).Select(i => scores[i, 1]));
        Assert.Equal(new[] { 4.0, 5.0, 6.0 }, model.Received.ValidationRowData?.SampleWeights?.ToArray());
        Assert.Same(validationX, given.ValidationFeatures);
    }

    [Fact]
    public async Task AGivenValidationSet_GoesThroughTheFittedPreprocessing()
    {
        var (x, y) = Data();
        var model = new RecordingModel();

        await Builder(model).ConfigurePreprocessing(new StandardScaler<double>())
            .BuildAsync(x, y, new RowData { ValidationFeatures = x, ValidationLabels = y });

        // Every training row is also a validation row, so its scaled features must be among the validation features.
        var validation = model.Received.ValidationFeatures
            ?? throw new InvalidOperationException("The validation set was dropped.");
        Assert.Equal(Rows, validation.Rows);
        for (int i = 0; i < model.Features.Rows; i++)
        {
            Assert.Contains(
                Enumerable.Range(0, Rows),
                r => Math.Abs(validation[r, 0] - model.Features[i, 0]) < 1e-12
                    && Math.Abs(validation[r, 1] - model.Features[i, 1]) < 1e-12);
        }

        Assert.True(Enumerable.Range(0, Rows).Max(r => validation[r, 0]) < 3.0, "The validation set was not scaled.");
    }

    [Fact]
    public async Task QueryGroups_StayWhole_AndTheFirstOnesTrain()
    {
        var (x, y) = Data();
        var model = new RecordingModel();

        await Builder(model).BuildAsync(
            x, y, new RowData { QueryGroups = Enumerable.Range(0, Rows).Select(i => i / 6).ToArray() });

        // 0.7 * 40 = 28 rows hold four whole groups of six.
        Assert.Equal(Enumerable.Range(0, 24).Select(i => (double)i), model.Features.GetColumn(0));
        Assert.Equal(Enumerable.Range(0, 24).Select(i => i / 6), model.Received.QueryGroups);
    }

    [Fact]
    public async Task CrossValidation_UsesTheWeights()
    {
        var (x, y) = Data();
        var folds = new AiDotNet.CrossValidators.KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
            new CrossValidationOptions { NumberOfFolds = 4 });

        var weighted = await Builder(new RidgeRegression<double>()).ConfigureCrossValidation(folds)
            .BuildAsync(x, y, new RowData { SampleWeights = WeightsFor(x) });

        var result = weighted.CrossValidationResult;
        Assert.NotNull(result);
        Assert.Equal(4, result.FoldResults.Count);
        foreach (var fold in result.FoldResults)
        {
            int[] training = fold.TrainingIndices ?? throw new InvalidOperationException("The fold has no training rows.");
            int[] validation = fold.ValidationIndices ?? throw new InvalidOperationException("The fold has no validation rows.");
            var trainX = AiDotNet.Data.BatchGather.Rows(x, training);
            var trainY = AiDotNet.Data.BatchGather.Elements(y, training);
            var heldOut = AiDotNet.Data.BatchGather.Rows(x, validation);
            var own = new RidgeRegression<double>();
            own.Train(trainX, trainY, WeightsFor(trainX));
            var unweighted = new RidgeRegression<double>();
            unweighted.Train(trainX, trainY);

            var expected = own.Predict(heldOut);
            Assert.Equal(expected.Length, fold.PredictedValues.Length);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], fold.PredictedValues[i], 10);
            Assert.True(
                Math.Abs(unweighted.Predict(heldOut)[0] - fold.PredictedValues[0]) > 1e-6, "The weights made no difference.");
        }
    }

    [Fact]
    public async Task TheFit_IsReportedAsOneEpoch()
    {
        var (x, y) = Data();
        int epochs = 0;
        double loss = 0.0;

        await Builder(new RidgeRegression<double>())
            .ConfigureTrainingCallback(progress =>
            {
                epochs++;
                loss = progress.Loss;
                return true;
            })
            .BuildAsync(x, y, new RowData { SampleWeights = WeightsFor(x) });

        Assert.Equal(1, epochs);
        Assert.True(loss > 0.0, "The epoch reported no training error.");
    }

    [Fact]
    public async Task AFeatureSearch_CannotUseRowData()
    {
        var (x, y) = Data();
        var model = new RidgeRegression<double>();
        var search = new NormalOptimizer<double, Matrix<double>, Vector<double>>(
            model, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MinimumFeatures = 1, MaximumFeatures = 1,
            });

        await Assert.ThrowsAsync<NotSupportedException>(() => Builder(model).ConfigureOptimizer(search)
            .BuildAsync(x, y, new RowData { SampleWeights = WeightsFor(x) }));
    }

    [Fact]
    public void AValidationSet_NeedsATargetForEveryRow()
    {
        var (x, y) = Data();
        var rowData = new RowData
        {
            ValidationFeatures = x, ValidationLabels = new Vector<double>(new[] { 1.0, 2.0 }),
        };

        var error = Assert.Throws<ArgumentException>(() => AiDotNet.Helpers.TrainingRows.Validate(rowData, y.Length));
        Assert.Contains("ValidationLabels", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0.7, 0.15, true, true)]
    [InlineData(0.6, 0.0, false, true)]
    public async Task ALoadersSplit_KeepsQueryGroupsWhole(
        double trainRatio, double validationRatio, bool hasValidation, bool hasTest)
    {
        var (x, y) = Data();
        int[] groups = Enumerable.Range(0, Rows).Select(i => i % 8).ToArray();
        var loader = new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(
            x, y, new RowData { QueryGroups = groups });
        await loader.LoadAsync();

        var (train, validation, test) = loader.Split(trainRatio, validationRatio, seed: 3);
        await train.LoadAsync();
        await validation.LoadAsync();
        await test.LoadAsync();

        // The first feature is the row number.
        var parts = new[] { train, validation, test }
            .Select(part => Enumerable.Range(0, part.Features.Rows).Select(i => (int)part.Features[i, 0]).ToArray()).ToArray();
        Assert.Equal(Enumerable.Range(0, Rows), parts.SelectMany(rows => rows).OrderBy(row => row));
        Assert.Equal(8, parts.Sum(rows => rows.Select(row => groups[row]).Distinct().Count()));
        Assert.True(parts[0].Length > 0, "No training rows.");
        Assert.Equal(hasValidation, parts[1].Length > 0);
        Assert.Equal(hasTest, parts[2].Length > 0);
    }

    [Fact]
    public void EachCallOfBuildAsync_PicksItsOverload()
    {
        var (x, y) = Data();
        var rowData = new RowData();
        var token = new System.Threading.CancellationTokenSource().Token;

        int ParametersOf(Action<IAiModelBuilder<double, Matrix<double>, Vector<double>>> call)
        {
            var builder = new Moq.Mock<IAiModelBuilder<double, Matrix<double>, Vector<double>>>();
            call(builder.Object);
            return Assert.Single(builder.Invocations).Method.GetParameters().Length;
        }

        // Three parameters: features, labels and the token. Four: the overload with the row data.
        Assert.Equal(3, ParametersOf(builder => builder.BuildAsync(x, y, token)));
        Assert.Equal(4, ParametersOf(builder => builder.BuildAsync(x, y)));
        Assert.Equal(4, ParametersOf(builder => builder.BuildAsync(x, y, rowData)));
        Assert.Equal(4, ParametersOf(builder => builder.BuildAsync(x, y, null)));
        Assert.Equal(3, ParametersOf(builder => builder.BuildAsync(x, y, default)));
        Assert.Equal(4, ParametersOf(builder => builder.BuildAsync(x, y, cancellationToken: token, rowData: null)));
    }

    [Fact]
    public async Task SettingsThatWouldBeLost_AreRejected()
    {
        var (x, y) = Data();
        var weights = new RowData { SampleWeights = WeightsFor(x) };

        async Task Rejected(
            string named, IAiModelBuilder<double, Matrix<double>, Vector<double>> builder, RowData rowData)
        {
            var error = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync(x, y, rowData));
            Assert.Contains(named, error.Message, StringComparison.Ordinal);
        }

        await Rejected("sample weights", Builder(new KNearestNeighborsRegression<double>()), weights);
        await Rejected(
            "QueryGroups", Builder(new RidgeRegression<double>()), new RowData { QueryGroups = new int[Rows] });
        await Rejected(
            "ConfigureTargetScaling", Builder(new RecordingModel()).ConfigureTargetScaling(),
            new RowData { InitialScores = x });
        await Rejected(
            "ConfigureFederatedLearning",
            Builder(new RidgeRegression<double>()).ConfigureFederatedLearning(new FederatedLearningOptions()), weights);
        await Assert.ThrowsAsync<ArgumentException>(
            () => Builder(new RidgeRegression<double>()).BuildAsync(
                x, y, new RowData { SampleWeights = new Vector<double>(new[] { 1.0 }) }));
        await Assert.ThrowsAsync<ArgumentException>(
            () => Builder(new RecordingModel()).BuildAsync(x, y, new RowData { ValidationFeatures = x }));
    }

    [Fact(Timeout = 60000)]
    public async Task RowData_PassesThroughATransformedLoaderAndItsSplit()
    {
        await Task.Yield();
        var x = new Tensor<double>(Enumerable.Range(0, Rows).Select(i => (double)i).ToArray(), new[] { Rows, 1 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        var rowData = new TrainingRowData<double, Tensor<double>, Tensor<double>>
        {
            SampleWeights = new Vector<double>(Enumerable.Range(0, Rows).Select(i => 1.0 + i).ToArray()),
        };
        IInputOutputDataLoader<double, Tensor<double>, Tensor<double>> loader = new TransformedDataLoader<double>(
            new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y, rowData),
            new IdentityTransform<double[]>());

        Assert.Same(rowData, loader.RowData);

        var train = loader.Split(0.5, 0.25, seed: 3).Train;
        var weights = train.RowData?.SampleWeights;
        Assert.NotNull(weights);
        Assert.Equal(train.Features.Shape[0], weights.Length);
        for (int i = 0; i < weights.Length; i++) Assert.Equal(1.0 + train.Features[i, 0], weights[i]);
    }

    /// <summary>Adds one to every value, so a value shows how often it was transformed.</summary>
    private static TransformedDataLoader<double> PlusOne(
        Tensor<double> x, Tensor<double> y, TrainingRowData<double, Tensor<double>, Tensor<double>> rowData)
        => new(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y, rowData),
            new LambdaTransform<double[], double[]>(row => row.Select(value => value + 1).ToArray()));

    [Fact(Timeout = 60000)]
    public async Task ATransformedLoader_TransformsEveryRowOnce()
    {
        await Task.Yield();
        var x = new Tensor<double>(Enumerable.Range(0, Rows).Select(i => (double)i).ToArray(), new[] { Rows, 1 });
        var y = new Tensor<double>(Enumerable.Range(0, Rows).Select(i => (double)i).ToArray(), new[] { Rows, 1 });
        var validation = new Tensor<double>(new[] { 100.0, 101.0 }, new[] { 2, 1 });
        var loader = PlusOne(x, y, new TrainingRowData<double, Tensor<double>, Tensor<double>>
        {
            ValidationFeatures = validation,
            ValidationLabels = validation,
        });
        IInputOutputDataLoader<double, Tensor<double>, Tensor<double>> typed = loader;

        static void AssertOnce(Tensor<double> features, Tensor<double> labels)
        {
            Assert.True(features.Shape[0] > 0);
            for (int i = 0; i < features.Shape[0]; i++) Assert.Equal(labels[i, 0] + 1, features[i, 0]);
        }

        for (int read = 0; read < 2; read++)
        {
            AssertOnce(typed.Features, typed.Labels);
            Assert.Equal(new[] { 101.0, 102.0 }, typed.RowData?.ValidationFeatures?.ToArray());
        }

        foreach (var (features, labels) in loader.GetBatches(batchSize: 7, seed: 3)) AssertOnce(features, labels);
        Assert.Equal(0.0, x[0, 0]);
        Assert.Equal(100.0, validation[0, 0]);

        var plain = PlusOne(x, y, new TrainingRowData<double, Tensor<double>, Tensor<double>>
        {
            SampleWeights = new Vector<double>(Enumerable.Repeat(1.0, Rows).ToArray()),
        });
        var (train, held, test) = plain.Split(0.5, 0.25, seed: 3);
        foreach (var part in new[] { train, held, test }) AssertOnce(part.Features, part.Labels);
    }

    /// <summary>Records the rows it is trained on.</summary>
    private sealed class RecordingNetwork : FeedForwardNeuralNetwork<double>
    {
        public RecordingNetwork(NeuralNetworkArchitecture<double> architecture)
            : base(architecture)
        {
        }

        public List<(double Feature, double Label)> Trained { get; } = new();

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            for (int i = 0; i < input.Shape[0]; i++) Trained.Add((input[i, 0], expectedOutput[i, 0]));
            base.Train(input, expectedOutput);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AnInMemoryBuild_TrainsOnTheTransformedRows()
    {
        var x = new Tensor<double>(Enumerable.Range(0, Rows).Select(i => i / 100.0).ToArray(), new[] { Rows, 1 });
        var loader = PlusOne(x, x, new TrainingRowData<double, Tensor<double>, Tensor<double>>());
        var network = new RecordingNetwork(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1));

        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 2, BatchSize = 8 }))
            .BuildAsync();

        Assert.NotEmpty(network.Trained);
        Assert.All(network.Trained, row => Assert.Equal(row.Label + 1, row.Feature, 12));
    }
}
