using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

public class OptimizationResultDatasetTests
{
    [Fact]
    public void DatasetStatisticsPreserveIdentityOnFirstReadAndReplacement()
    {
        var result = new OptimizationResult<float, Tensor<float>, Tensor<float>>();
        var split = result.TrainingResult;
        var reads = Enumerable.Range(0, 16).AsParallel().Select(_ => split.PredictionStats).ToArray();
        Assert.All(reads, stats => Assert.Same(split.PredictionStats, stats));
        Assert.NotSame(split.PredictionStats, result.ValidationResult.PredictionStats);
        Assert.NotSame(split.ActualBasicStats, split.PredictedBasicStats);

        split.ErrorStats = result.TestResult.ErrorStats;
        split.ActualBasicStats = result.TestResult.ActualBasicStats;
        split.PredictedBasicStats = result.TestResult.PredictedBasicStats;
        split.PredictionStats = result.TestResult.PredictionStats;
        Assert.Same(result.TestResult.ErrorStats, split.ErrorStats);
        Assert.Same(result.TestResult.ActualBasicStats, split.ActualBasicStats);
        Assert.Same(result.TestResult.PredictedBasicStats, split.PredictedBasicStats);
        Assert.Same(result.TestResult.PredictionStats, split.PredictionStats);

        // Existing callers can explicitly clear a mutable statistic.
        split.PredictionStats = null!;
        Assert.Null(split.PredictionStats);
    }
}
