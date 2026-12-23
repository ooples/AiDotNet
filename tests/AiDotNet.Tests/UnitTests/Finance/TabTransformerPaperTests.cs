using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Risk;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The risk models that predict a value at risk with a network for tables (QuantileRiskModelBase), on TabTransformer.
/// </summary>
public class TabTransformerPaperTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int columns = 2)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: columns, outputSize: 1);

    private static TabTransformerRiskOptions<double> Small(double confidence = 0.95) => new()
    {
        NumFeatures = 2,
        ConfidenceLevel = confidence,
        Seed = 5,
        Network = new TabTransformerOptions<double>
        {
            EmbeddingDimension = 8, NumHeads = 2, NumLayers = 1, CategoricalCardinalities = [2], LearningRate = 3e-3,
            AttentionDropoutRate = 0, FeedForwardDropoutRate = 0, ResidualDropoutRate = 0,
        },
    };

    // An uninformative number and a rating. The loss is normal with deviation 1 for rating 0 and 3 for rating 1.
    private static (Tensor<double> X, Tensor<double> Loss) Market(int rows, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<double>([rows, 2]);
        var loss = new Tensor<double>([rows, 1]);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = random.NextDouble() - 0.5;
            x[i, 1] = i % 2;
            double normal = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            loss[i, 0] = (1 + 2 * (i % 2)) * normal;
        }
        return (x, loss);
    }

    private static Tensor<double> Row(double rating) => new([1, 2], new Vector<double>([0.1, rating]));

    [Fact(Timeout = 300000)]
    public async Task TrainedModel_MeetsItsConfidenceLevelOnUnseenData()
    {
        await Task.Yield();
        var model = new TabTransformer<double>(Architecture(), Small());
        // New rows for every step, so the model can't learn the noise of a few by heart.
        for (int i = 0; i < 300; i++)
        {
            var (x, loss) = Market(2000, seed: 100 + i);
            model.Train(x, loss);
        }

        // Rejection level 1%, 2000 rows the model hasn't seen, fixed seed.
        var (unseen, realized) = Market(2000, seed: 2);
        var test = model.BacktestCoverage(unseen, realized, significanceLevel: 0.01);
        Assert.Equal(2000, test.Observations);
        Assert.Equal(0.05, test.ExpectedRate, 12);
        Assert.False(test.IsRejected, $"{test.Exceptions} of 2000 losses exceed the value at risk (p = {test.PValue}).");

        // Losses are positive: the 95% quantiles are 1.645 and 3 * 1.645.
        Assert.InRange(model.CalculateRisk(Row(0)), 1.2, 2.2);
        Assert.InRange(model.CalculateRisk(Row(1)), 3.9, 6.1);

        // Returns instead of losses, or a market twice as wild, must be noticed.
        var doubled = new Tensor<double>([2000, 1]);
        for (int i = 0; i < 2000; i++) doubled[i, 0] = 2 * realized[i, 0];
        Assert.True(model.BacktestCoverage(unseen, doubled, 0.01).IsRejected);
    }

    // Kupiec 1995, table 1: the test at 5% accepts 7 to 20 exceptions of 255 at p = 0.05 and 5 to 16 of 1000 at p = 0.01.
    [Theory]
    [InlineData(255, 0.05, 7, 20)]
    [InlineData(1000, 0.01, 5, 16)]
    public void KupiecTest_AcceptsThePublishedRange(int observations, double rate, int first, int last)
    {
        for (int exceptions = 0; exceptions <= 3 * last; exceptions++)
            Assert.Equal(exceptions < first || exceptions > last, new KupiecTestResult(observations, exceptions, rate, 0.05).IsRejected);
    }

    [Fact]
    public void KupiecTest_ReportsStatisticAndProbability()
    {
        var test = new KupiecTestResult(255, 21, 0.05, 0.05);
        Assert.Equal(4.74183360363196, test.Statistic, 10);
        Assert.Equal(0.02943768009492837, test.PValue, 10);
        Assert.Equal(1.0, new KupiecTestResult(100, 5, 0.05, 0.05).PValue, 6);
        Assert.Equal(0.023574450485912918, new KupiecTestResult(255, 0, 0.01, 0.05).PValue, 10);
    }

    [Fact(Timeout = 60000)]
    public async Task Prediction_KeepsTheSignOfTheLosses()
    {
        await Task.Yield();
        // Every case is a gain of 5, so even the bad cases are: the value at risk goes negative.
        var options = Small();
        options.Network.LearningRate = 3e-2;
        var model = new TabTransformer<double>(Architecture(), options);
        var x = Market(32, seed: 1).X;
        var gains = new Tensor<double>([32, 1]);
        for (int i = 0; i < 32; i++) gains[i, 0] = -5;
        for (int i = 0; i < 300; i++) model.Train(x, gains);
        Assert.InRange(model.CalculateRisk(Row(0)), -7.0, -3.0);
    }

    [Fact(Timeout = 60000)]
    public async Task AdjustForRisk_CapsEachPositionAtItsBudget()
    {
        await Task.Yield();
        var model = new TabTransformer<double>(Architecture(), Small());
        var x = Market(6, seed: 3).X;
        var risks = model.Predict(x);
        var sizes = new Tensor<double>([6]);
        for (int i = 0; i < 6; i++) sizes[i] = 10 * i;

        var adjusted = model.AdjustForRisk(sizes, x, 0.5);

        for (int i = 0; i < 6; i++)
        {
            double expected = risks[i] > 0 ? Math.Min(sizes[i], 0.5 / risks[i]) : sizes[i];
            Assert.Equal(expected, adjusted[i], 10);
            Assert.True(adjusted[i] * risks[i] <= 0.5 + 1e-9);
        }
        Assert.Throws<ArgumentException>(() => model.AdjustForRisk(sizes, x, -1.0));
        Assert.Throws<ArgumentException>(() => model.AdjustForRisk(new Tensor<double>([5]), x, 0.5));
        sizes[2] = -1;
        Assert.Throws<ArgumentException>(() => model.AdjustForRisk(sizes, x, 0.5));
        Assert.Contains("features", Assert.Throws<NotSupportedException>(() => model.AdjustForRisk(sizes, 0.5)).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task WrongUse_IsRefused()
    {
        await Task.Yield();
        void Refused(Action<TabTransformerRiskOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(options.Validate);
            Assert.ThrowsAny<ArgumentException>(() => new TabTransformer<double>(Architecture(), options));
        }
        Refused(o => o.ConfidenceLevel = 0);
        Refused(o => o.ConfidenceLevel = 1);
        Refused(o => o.ConfidenceLevel = double.NaN);
        Refused(o => o.TimeHorizon = 0);
        Refused(o => o.LossFunction = new MeanSquaredErrorLoss<double>());
        Refused(o => o.Network.NumHeads = 3);
        Refused(o => o.Network.CategoricalCardinalities = [2, 2, 2]);

        var model = new TabTransformer<double>(Architecture(), Small());
        var (x, loss) = Market(4, seed: 1);
        Assert.Contains("Predict", Assert.Throws<ArgumentException>(() => model.CalculateRisk(x)).Message);
        Assert.Throws<ArgumentException>(() => model.BacktestCoverage(x, new Tensor<double>([3, 1])));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.BacktestCoverage(x, loss, 1.0));
        loss[2, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.BacktestCoverage(x, loss));
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The start and end of the layers the model built when it predicted an expected value.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 2, outputSize: 1, layers:
            [
                new FeatureTokenizerLayer<double>(2, 8), new GlobalPoolingLayer<double>(PoolingType.Average),
                new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()),
            ]);
        var earlier = new TabTransformer<double>(architecture, Small());
        earlier.Predict(Row(0));
        byte[] file = earlier.Serialize();
        var current = new TabTransformer<double>(Architecture(), Small());
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => current.Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsSavesLoadsAndClones()
    {
        var (x, loss) = Market(64, seed: 1);
        var model = new TabTransformer<double>(Architecture(), Small());
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 60 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, loss))
            .BuildAsync();
        double risk = model.CalculateRisk(Row(1));

        var restored = new TabTransformer<double>(Architecture(), Small());
        restored.Deserialize(model.Serialize());
        Assert.Equal(risk, restored.CalculateRisk(Row(1)), 12);
        var clone = Assert.IsType<TabTransformer<double>>(model.Clone());
        Assert.Equal(risk, clone.CalculateRisk(Row(1)), 12);
        Assert.Equal(0.95, clone.ConfidenceLevel);
    }
}
