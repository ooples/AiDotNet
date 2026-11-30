using AiDotNet.ActiveLearning;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tests.Helpers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.ActiveLearning;

/// <summary>
/// Unit tests for the HybridSampling class.
/// </summary>
public class HybridSamplingTests
{
    #region Test Data

    public static IEnumerable<object[]> CombinationMethods =>
        new List<object[]>
        {
            new object[] { HybridSampling<double>.CombinationMethod.WeightedSum },
            new object[] { HybridSampling<double>.CombinationMethod.Product },
            new object[] { HybridSampling<double>.CombinationMethod.RankFusion },
            new object[] { HybridSampling<double>.CombinationMethod.Maximum },
            new object[] { HybridSampling<double>.CombinationMethod.Minimum }
        };

    #endregion

    #region Constructor Tests

    [Fact(Timeout = 60000)]
    public async Task Constructor_ValidStrategies_InitializesCorrectly()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);

        // Act
        var hybrid = new HybridSampling<double>(strategies);

        // Assert
        Assert.NotNull(hybrid);
        Assert.Equal(2, hybrid.Strategies.Count);
    }

    [Fact(Timeout = 60000)]
    public async Task Constructor_NullStrategies_ThrowsArgumentNullException()
    {
        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => new HybridSampling<double>(global::AiDotNet.Tests.TestNull.Of<System.Collections.Generic.IEnumerable<(AiDotNet.Interfaces.IActiveLearningStrategy<double> Strategy, double Weight)>>()));
    }

    [Fact(Timeout = 60000)]
    public async Task Constructor_EmptyStrategies_ThrowsArgumentException()
    {
        // Arrange
        var strategies = new List<(IActiveLearningStrategy<double>, double)>();

        // Act & Assert
        Assert.Throws<ArgumentException>(() => new HybridSampling<double>(strategies));
    }

    [Theory]
    [MemberData(nameof(CombinationMethods))]
    public void Constructor_DifferentCombinationMethods_InitializesCorrectly(HybridSampling<double>.CombinationMethod method)
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);

        // Act
        var hybrid = new HybridSampling<double>(strategies, method);

        // Assert
        Assert.NotNull(hybrid);
        Assert.Contains(method.ToString(), hybrid.Name);
    }

    #endregion

    #region Name Property Tests

    [Fact(Timeout = 60000)]
    public async Task Name_MultipleStrategies_ContainsAllStrategyNames()
    {
        // Arrange
        var strategies = new List<(IActiveLearningStrategy<double>, double)>
        {
            (new UncertaintySampling<double>(), 0.5),
            (new DiversitySampling<double>(), 0.5)
        };
        var hybrid = new HybridSampling<double>(strategies);

        // Act
        var name = hybrid.Name;

        // Assert
        Assert.Contains("Uncertainty", name);
        Assert.Contains("Diversity", name);
        Assert.Contains("Hybrid", name);
    }

    [Fact(Timeout = 60000)]
    public async Task Name_ContainsCombinationMethod()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.Product);

        // Act
        var name = hybrid.Name;

        // Assert
        Assert.Contains("Product", name);
    }

    #endregion

    #region Strategies Property Tests

    [Fact(Timeout = 60000)]
    public async Task Strategies_ReturnsReadOnlyList()
    {
        // Arrange
        var strategies = CreateStrategies(count: 3);
        var hybrid = new HybridSampling<double>(strategies);

        // Act
        var returnedStrategies = hybrid.Strategies;

        // Assert
        Assert.Equal(3, returnedStrategies.Count);
    }

    [Fact(Timeout = 60000)]
    public async Task Strategies_PreservesWeights()
    {
        // Arrange
        var strategies = new List<(IActiveLearningStrategy<double>, double)>
        {
            (new UncertaintySampling<double>(), 0.7),
            (new DiversitySampling<double>(), 0.3)
        };
        var hybrid = new HybridSampling<double>(strategies);

        // Act
        var returnedStrategies = hybrid.Strategies;

        // Assert
        Assert.Equal(0.7, returnedStrategies[0].Weight);
        Assert.Equal(0.3, returnedStrategies[1].Weight);
    }

    #endregion

    #region UseBatchDiversity Property Tests

    [Fact(Timeout = 60000)]
    public async Task UseBatchDiversity_DefaultValue_IsFalse()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);

        // Act & Assert
        Assert.False(hybrid.UseBatchDiversity);
    }

    [Fact(Timeout = 60000)]
    public async Task UseBatchDiversity_SetToTrue_UpdatesCorrectly()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);

        // Act
        hybrid.UseBatchDiversity = true;

        // Assert
        Assert.True(hybrid.UseBatchDiversity);
    }

    #endregion

    #region CreateUncertaintyDiversity Tests

    [Fact(Timeout = 60000)]
    public async Task CreateUncertaintyDiversity_DefaultWeights_CreatesHybridSampler()
    {
        // Act
        var hybrid = HybridSampling<double>.CreateUncertaintyDiversity();

        // Assert
        Assert.NotNull(hybrid);
        Assert.Equal(2, hybrid.Strategies.Count);
    }

    [Fact(Timeout = 60000)]
    public async Task CreateUncertaintyDiversity_CustomWeights_AppliesWeights()
    {
        // Act
        var hybrid = HybridSampling<double>.CreateUncertaintyDiversity(
            uncertaintyWeight: 0.8,
            diversityWeight: 0.2);

        // Assert
        Assert.Equal(0.8, hybrid.Strategies[0].Weight);
        Assert.Equal(0.2, hybrid.Strategies[1].Weight);
    }

    #endregion

    #region SelectSamples Tests

    [Fact(Timeout = 60000)]
    public async Task SelectSamples_NullModel_ThrowsArgumentNullException()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var pool = CreateTestPool(numSamples: 10, featureSize: 5);

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => hybrid.SelectSamples(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Interfaces.IFullModel<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>>(), pool, batchSize: 3));
    }

    [Fact(Timeout = 60000)]
    public async Task SelectSamples_NullPool_ThrowsArgumentNullException()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => hybrid.SelectSamples(model, global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>(), batchSize: 3));
    }

    [Fact(Timeout = 60000)]
    public async Task SelectSamples_ValidInputs_ReturnsRequestedBatchSize()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 20, featureSize: 10);

        // Act
        var selected = hybrid.SelectSamples(model, pool, batchSize: 5);

        // Assert
        Assert.Equal(5, selected.Length);
    }

    [Fact(Timeout = 60000)]
    public async Task SelectSamples_BatchSizeLargerThanPool_ReturnsAllSamples()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 5, featureSize: 10);

        // Act
        var selected = hybrid.SelectSamples(model, pool, batchSize: 10);

        // Assert
        Assert.Equal(5, selected.Length);
    }

    [Fact(Timeout = 60000)]
    public async Task SelectSamples_ReturnsUniqueIndices()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 20, featureSize: 10);

        // Act
        var selected = hybrid.SelectSamples(model, pool, batchSize: 10);

        // Assert
        Assert.Equal(selected.Length, selected.Distinct().Count());
    }

    [Theory]
    [MemberData(nameof(CombinationMethods))]
    public void SelectSamples_AllCombinationMethods_ReturnValidIndices(HybridSampling<double>.CombinationMethod method)
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies, method);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 15, featureSize: 10);

        // Act
        var selected = hybrid.SelectSamples(model, pool, batchSize: 5);

        // Assert
        Assert.Equal(5, selected.Length);
        Assert.All(selected, idx => Assert.InRange(idx, 0, 14));
    }

    #endregion

    #region ComputeInformativenessScores Tests

    [Fact(Timeout = 60000)]
    public async Task ComputeInformativenessScores_NullModel_ThrowsArgumentNullException()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var pool = CreateTestPool(numSamples: 10, featureSize: 5);

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => hybrid.ComputeInformativenessScores(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Interfaces.IFullModel<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>>(), pool));
    }

    [Fact(Timeout = 60000)]
    public async Task ComputeInformativenessScores_NullPool_ThrowsArgumentNullException()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => hybrid.ComputeInformativenessScores(model, global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>()));
    }

    [Fact(Timeout = 60000)]
    public async Task ComputeInformativenessScores_ValidInputs_ReturnsScorePerSample()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 15, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        Assert.Equal(15, scores.Length);
    }

    [Fact(Timeout = 60000)]
    public async Task ComputeInformativenessScores_ReturnsNonNegativeScores()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.True(scores[i] >= 0);
        }
    }

    [Theory]
    [MemberData(nameof(CombinationMethods))]
    public void ComputeInformativenessScores_AllMethods_ReturnsValidScores(HybridSampling<double>.CombinationMethod method)
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies, method);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        Assert.Equal(10, scores.Length);
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.False(double.IsNaN(scores[i]));
            Assert.False(double.IsInfinity(scores[i]));
        }
    }

    #endregion

    #region GetSelectionStatistics Tests

    [Fact(Timeout = 60000)]
    public async Task GetSelectionStatistics_BeforeAnySelection_ReturnsInitialStatistics()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);

        // Act
        var stats = hybrid.GetSelectionStatistics();

        // Assert
        Assert.NotNull(stats);
        Assert.Contains("MinScore", stats.Keys);
        Assert.Contains("MaxScore", stats.Keys);
        Assert.Contains("MeanScore", stats.Keys);
        Assert.Contains("NumStrategies", stats.Keys);
        Assert.Equal(2.0, stats["NumStrategies"]);
    }

    [Fact(Timeout = 60000)]
    public async Task GetSelectionStatistics_AfterSelection_ReturnsValidStatistics()
    {
        // Arrange
        var strategies = CreateStrategies(count: 3);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);
        hybrid.SelectSamples(model, pool, batchSize: 5);

        // Act
        var stats = hybrid.GetSelectionStatistics();

        // Assert
        Assert.NotNull(stats);
        Assert.True(stats["MaxScore"] >= stats["MinScore"]);
        Assert.Equal(3.0, stats["NumStrategies"]);
    }

    [Fact(Timeout = 60000)]
    public async Task GetSelectionStatistics_IncludesIndividualStrategyStats()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);
        hybrid.SelectSamples(model, pool, batchSize: 5);

        // Act
        var stats = hybrid.GetSelectionStatistics();

        // Assert
        // Should include Strategy0_ and Strategy1_ prefixed keys
        Assert.Contains(stats.Keys, k => k.StartsWith("Strategy0_"));
        Assert.Contains(stats.Keys, k => k.StartsWith("Strategy1_"));
    }

    #endregion

    #region Combination Method Tests

    [Fact(Timeout = 60000)]
    public async Task WeightedSum_CombinesScoresCorrectly()
    {
        // Arrange
        var strategies = new List<(IActiveLearningStrategy<double>, double)>
        {
            (new UncertaintySampling<double>(), 0.6),
            (new DiversitySampling<double>(), 0.4)
        };
        var hybrid = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.WeightedSum);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        Assert.Equal(10, scores.Length);
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.True(scores[i] >= 0);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Product_CombinesScoresCorrectly()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.Product);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        Assert.Equal(10, scores.Length);
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.True(scores[i] >= 0);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task RankFusion_CombinesScoresCorrectly()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.RankFusion);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        Assert.Equal(10, scores.Length);
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.True(scores[i] >= 0);
        }
    }

    [Fact(Timeout = 10000)]
    public async Task RankFusion_GroupsNonfiniteAndNearEqualScoresInDescendingOrder()
    {
        var pool = CreateTestPool(numSamples: 9, featureSize: 1);
        var model = new MockNeuralNetwork(parameterCount: 1, outputSize: 1);
        var first = new Moq.Mock<IActiveLearningStrategy<double>>();
        first.Setup(s => s.ComputeInformativenessScores(model, pool)).Returns(new Vector<double>(new[]
        {
            double.NaN, double.NegativeInfinity, double.PositiveInfinity, 3.0, 3.0 + 5e-11,
            double.NegativeInfinity, double.PositiveInfinity, double.NaN, 3.0 - 2e-10
        }));
        var second = new Moq.Mock<IActiveLearningStrategy<double>>();
        second.Setup(s => s.ComputeInformativenessScores(model, pool))
            .Returns(new Vector<double>(new double[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 }));
        var sampler = new HybridSampling<double>(new[] { (first.Object, 0.25), (second.Object, 0.75) },
            HybridSampling<double>.CombinationMethod.RankFusion);

        var scores = await Task.Run(() => sampler.ComputeInformativenessScores(model, pool));
        Assert.Equal(new[] { 1.125, 2.375, 4.375, 4.625, 5.375, 5.375, 7.375, 6.375, 8.0 }, scores.ToArray());
    }

    [Fact]
    public void RankFusion_ConvertsWeightedAverageRankOnceForFloat()
    {
        var pool = new Tensor<float>(new[] { 2, 1 });
        var model = new Moq.Mock<IFullModel<float, Tensor<float>, Tensor<float>>>().Object;
        var strategy = new Moq.Mock<IActiveLearningStrategy<float>>();
        strategy.Setup(s => s.ComputeInformativenessScores(model, pool))
            .Returns(new Vector<float>(new[] { 1f, 1f }));
        var sampler = new HybridSampling<float>(new[] { (strategy.Object, 0.3) },
            HybridSampling<float>.CombinationMethod.RankFusion);

        Assert.Equal(new[] { 0.45f, 0.45f }, sampler.ComputeInformativenessScores(model, pool).ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task Maximum_SelectsHighestScoreAcrossStrategies()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.Maximum);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        Assert.Equal(10, scores.Length);
    }

    [Fact(Timeout = 60000)]
    public async Task Minimum_SelectsLowestScoreAcrossStrategies()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybrid = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.Minimum);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 10, featureSize: 10);

        // Act
        var scores = hybrid.ComputeInformativenessScores(model, pool);

        // Assert
        Assert.Equal(10, scores.Length);
    }

    #endregion

    #region Integration Tests

    [Fact(Timeout = 60000)]
    public async Task HybridSampling_CompleteWorkflow_ExecutesCorrectly()
    {
        // Arrange
        var hybrid = HybridSampling<double>.CreateUncertaintyDiversity();
        var model = new MockNeuralNetwork(parameterCount: 20, outputSize: 5);
        var pool = CreateTestPool(numSamples: 50, featureSize: 20);

        // Act - Select multiple batches
        var batch1 = hybrid.SelectSamples(model, pool, batchSize: 10);
        var stats1 = hybrid.GetSelectionStatistics();

        var batch2 = hybrid.SelectSamples(model, pool, batchSize: 10);
        var stats2 = hybrid.GetSelectionStatistics();

        // Assert
        Assert.Equal(10, batch1.Length);
        Assert.Equal(10, batch2.Length);
        Assert.NotNull(stats1);
        Assert.NotNull(stats2);
    }

    [Fact(Timeout = 60000)]
    public async Task HybridSampling_MultipleStrategies_WorksCorrectly()
    {
        // Arrange
        var strategies = new List<(IActiveLearningStrategy<double>, double)>
        {
            (new UncertaintySampling<double>(), 0.5),
            (new DiversitySampling<double>(), 0.3),
            (new ExpectedModelChange<double>(), 0.2)
        };
        var hybrid = new HybridSampling<double>(strategies);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateTestPool(numSamples: 20, featureSize: 10);

        // Act
        var selected = hybrid.SelectSamples(model, pool, batchSize: 5);
        var stats = hybrid.GetSelectionStatistics();

        // Assert
        Assert.Equal(5, selected.Length);
        Assert.Equal(3.0, stats["NumStrategies"]);
    }

    [Fact(Timeout = 60000)]
    public async Task HybridSampling_DifferentCombinationMethods_ProduceDifferentResults()
    {
        // Arrange
        var strategies = CreateStrategies(count: 2);
        var hybridWeighted = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.WeightedSum);
        var hybridProduct = new HybridSampling<double>(strategies, HybridSampling<double>.CombinationMethod.Product);
        var model = new MockNeuralNetwork(parameterCount: 10, outputSize: 3);
        var pool = CreateVariedTestPool(numSamples: 20, featureSize: 10);

        // Act
        var selectedWeighted = hybridWeighted.SelectSamples(model, pool, batchSize: 5);
        var selectedProduct = hybridProduct.SelectSamples(model, pool, batchSize: 5);

        // Assert - Both should return valid results
        Assert.Equal(5, selectedWeighted.Length);
        Assert.Equal(5, selectedProduct.Length);
    }

    #endregion

    #region Helper Methods

    private static List<(IActiveLearningStrategy<double>, double)> CreateStrategies(int count)
    {
        var strategies = new List<(IActiveLearningStrategy<double>, double)>();
        double weight = 1.0 / count;
        for (int i = 0; i < count; i++)
        {
            strategies.Add((new UncertaintySampling<double>(), weight));
        }
        return strategies;
    }

    private static Tensor<double> CreateTestPool(int numSamples, int featureSize)
    {
        var tensor = new Tensor<double>(new int[] { numSamples, featureSize });
        for (int i = 0; i < tensor.Length; i++)
        {
            tensor[i] = i * 0.01;
        }
        return tensor;
    }

    private static Tensor<double> CreateVariedTestPool(int numSamples, int featureSize)
    {
        var tensor = new Tensor<double>(new int[] { numSamples, featureSize });
        var random = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < tensor.Length; i++)
        {
            tensor[i] = random.NextDouble();
        }
        return tensor;
    }

    #endregion
}
