using AiDotNet.Enums;
using AiDotNet.Finance.AutoML;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML;

/// <summary>AutoML looks for the lowest value of an error or a distance and for the highest value of a score.</summary>
public class AutoMLMetricDirectionTests
{
    [Theory]
    [InlineData(MetricType.RMSE, false)]
    [InlineData(MetricType.MaxError, false)]
    [InlineData(MetricType.MedianAbsoluteError, false)]
    [InlineData(MetricType.TheilUStatistic, false)]
    [InlineData(MetricType.CRPS, false)]
    [InlineData(MetricType.EuclideanDistance, false)]
    [InlineData(MetricType.HammingDistance, false)]
    [InlineData(MetricType.DaviesBouldinIndex, false)]
    [InlineData(MetricType.VariationOfInformation, false)]
    [InlineData(MetricType.R2, true)]
    [InlineData(MetricType.Accuracy, true)]
    [InlineData(MetricType.SilhouetteScore, true)]
    public void EveryMetric_IsRankedTheRightWay(MetricType metric, bool higherIsBetter)
        => Assert.Equal(higherIsBetter, AiModelBuilder<double, Matrix<double>, Vector<double>>.IsHigherBetter(metric));

    [Theory]
    [InlineData(MetricType.RMSE, false)]
    [InlineData(MetricType.MedianAbsoluteError, false)]
    [InlineData(MetricType.TheilUStatistic, false)]
    [InlineData(MetricType.CRPS, false)]
    [InlineData(MetricType.R2, true)]
    public void AFinancialSearch_RanksTheMetricTheSameWay(MetricType metric, bool higherIsBetter)
        => Assert.Equal(higherIsBetter, new FinancialAutoML<double>(
            new FinancialAutoMLOptions<double> { OptimizationMetricOverride = metric }).MaximizeOptimizationMetric);
}
