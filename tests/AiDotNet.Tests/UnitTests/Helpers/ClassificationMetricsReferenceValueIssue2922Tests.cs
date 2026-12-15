using AiDotNet.Evaluation.Metrics.Classification;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Issue #2922: classification metrics checked against scikit-learn reference values.
/// </summary>
public class ClassificationMetricsReferenceValueIssue2922Tests
{
    private static readonly double[] Probabilities =
    {
        0.7, 0.2, 0.1, 0.3, 0.3, 0.4, 0.2, 0.2, 0.6, 0.1, 0.5, 0.4, 0.3, 0.4, 0.3, 0.4, 0.4, 0.2
    };

    [Fact]
    public void Mcc_BinaryLabelsOtherThanZeroOne()
    {
        double[] y = { 0, 0, 2, 2, 2, 0, 2, 0 };
        double[] p = { 0, 2, 2, 2, 0, 0, 2, 0 };
        var mcc = new MatthewsCorrelationCoefficientMetric<double>();
        Assert.Equal(0.5, mcc.Compute(p, y), 12);  // sklearn matthews_corrcoef
        Assert.Equal(1.0, mcc.Compute(y, y), 12);
    }

    [Fact]
    public void Mcc_BinaryZeroOneLabels_Unchanged()
    {
        double[] y = { 1, 0, 1, 1, 0, 0, 1, 0 };
        double[] p = { 1, 0, 0, 1, 0, 1, 1, 0 };
        // TP 3, TN 3, FP 1, FN 1: (9 - 1) / sqrt(4 * 4 * 4 * 4) = 0.5
        Assert.Equal(0.5, new MatthewsCorrelationCoefficientMetric<double>().Compute(p, y), 12);
        Assert.Equal(0.5, new MatthewsCorrelationCoefficientMetric<double>(1.0).Compute(p, y), 12);
    }

    [Fact]
    public void Mcc_ExplicitPositiveLabelThatNeverOccurs_Throws()
    {
        double[] y = { 0, 0, 2, 2 };
        Assert.Throws<ArgumentException>(() => new MatthewsCorrelationCoefficientMetric<double>(1.0).Compute(y, y));
    }

    [Fact]
    public void MultiClassAucAndLogLoss_MapLabelsOutsideZeroToK()
    {
        double[] y = { 3, 5, 7, 7, 5, 3 };
        double[] yIndex = { 0, 1, 2, 2, 1, 0 };
        double aucMapped = new AUCROCMetric<double>().Compute(Probabilities, y, 3);
        double aucIndex = new AUCROCMetric<double>().Compute(Probabilities, yIndex, 3);
        Assert.Equal(0.8333333333333334, aucMapped, 10); // sklearn roc_auc_score(multi_class='ovr')
        Assert.Equal(aucIndex, aucMapped, 12);

        double lossMapped = new LogLossMetric<double>().Compute(Probabilities, y, 3);
        Assert.Equal(0.8034, lossMapped, 4); // sklearn log_loss
        Assert.Equal(new LogLossMetric<double>().Compute(Probabilities, yIndex, 3), lossMapped, 12);
    }

    [Fact]
    public void MultiClassLogLoss_UnmatchableLabels_Throw()
    {
        double[] y = { 3, 5, 3, 5, 3, 5 };
        Assert.Throws<ArgumentException>(() => new LogLossMetric<double>().Compute(Probabilities, y, 3));
    }

    [Fact]
    public void HingeLoss_UsesScoresAsMargins()
    {
        var hinge = new HingeLossMetric<double>();
        double[] scores = { -0.1, 0.0, 0.5, 0.99, 1.01 };
        double[] expected = { 1.1, 1.0, 0.5, 0.01, 0.0 }; // sklearn hinge_loss
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.Equal(expected[i], hinge.Compute(new[] { scores[i] }, new[] { 1.0 }), 12);
        }

        double[] dec = { -1.5, 0.3, 0.9, 1.1, -0.2, -0.7, 2.0, 0.6, 0.5, 0.95 };
        double[] labels = { 0, 0, 1, 1, 1, 0, 1, 0, 1, 1 };
        Assert.Equal(0.505, hinge.Compute(dec, labels), 12);
    }

    [Fact]
    public void MultiClassBrier_SumsOverClasses()
    {
        double[] y = { 0, 1, 2, 2, 1, 0 };
        Assert.Equal(0.47333333333333333, new BrierScoreMetric<double>().Compute(Probabilities, y, 3), 12);
    }
}
