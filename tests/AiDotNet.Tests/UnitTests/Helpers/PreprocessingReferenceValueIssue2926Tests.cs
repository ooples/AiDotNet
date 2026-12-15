using AiDotNet.Preprocessing.DimensionalityReduction;
using AiDotNet.Preprocessing.FeatureGeneration;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Issue #2926: PolynomialFeatures column order and PCA explained-variance length, against scikit-learn.
/// </summary>
public class PreprocessingReferenceValueIssue2926Tests
{
    [Fact]
    public void PolynomialFeatures_UseScikitLearnOrder()
    {
        var x = new Matrix<double>(1, 2);
        x[0, 0] = 2;
        x[0, 1] = 3;
        var o = new PolynomialFeatures<double>(2).FitTransform(x);
        double[] expected = { 1, 2, 3, 4, 6, 9 }; // sklearn: 1, a, b, a^2, ab, b^2
        Assert.Equal(expected.Length, o.Columns);
        for (int j = 0; j < expected.Length; j++)
        {
            Assert.Equal(expected[j], o[0, j], 12);
        }
    }

    [Fact]
    public void PolynomialFeatures_InteractionOnly_UseScikitLearnOrder()
    {
        var x = new Matrix<double>(1, 4);
        double[] values = { 2, 3, 5, 7 };
        for (int j = 0; j < 4; j++) x[0, j] = values[j];
        var o = new PolynomialFeatures<double>(3, interactionOnly: true, includeBias: false).FitTransform(x);

        // sklearn: x0, x1, x2, x3, x0x1, x0x2, x0x3, x1x2, x1x3, x2x3, x0x1x2, x0x1x3, x0x2x3, x1x2x3
        double[] expected = { 2, 3, 5, 7, 6, 10, 14, 15, 21, 35, 30, 42, 70, 105 };
        Assert.Equal(expected.Length, o.Columns);
        for (int j = 0; j < expected.Length; j++)
        {
            Assert.Equal(expected[j], o[0, j], 12);
        }
    }

    [Fact]
    public void Pca_ExplainedVariance_HasOneEntryPerKeptComponent()
    {
        double[,] data =
        {
            { 2.5, 2.4, 0.5, 1.0 }, { 0.5, 0.7, 1.5, 2.0 }, { 2.2, 2.9, 0.2, 0.4 },
            { 1.9, 2.2, 0.9, 1.1 }, { 3.1, 3.0, 0.3, 0.8 }, { 2.3, 2.7, 1.1, 1.9 }
        };
        var x = new Matrix<double>(6, 4);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 4; j++)
                x[i, j] = data[i, j];

        var full = new PCA<double>();
        full.Fit(x);
        var pca = new PCA<double>(nComponents: 2);
        pca.Fit(x);

        Assert.NotNull(pca.ExplainedVariance);
        Assert.NotNull(pca.ExplainedVarianceRatio);
        Assert.NotNull(full.ExplainedVariance);
        Assert.NotNull(full.ExplainedVarianceRatio);
        var variance = pca.ExplainedVariance ?? throw new InvalidOperationException();
        var ratio = pca.ExplainedVarianceRatio ?? throw new InvalidOperationException();
        var fullVariance = full.ExplainedVariance ?? throw new InvalidOperationException();
        var fullRatio = full.ExplainedVarianceRatio ?? throw new InvalidOperationException();

        Assert.Equal(2, variance.Length);
        Assert.Equal(2, ratio.Length);
        Assert.Equal(4, fullRatio.Length);
        Assert.Equal(fullVariance[0], variance[0], 12);
        Assert.Equal(fullVariance[1], variance[1], 12);
        double kept = ratio[0] + ratio[1];
        Assert.True(kept < 1.0 - 1e-6, $"kept ratio {kept}");
        Assert.Equal(fullRatio[0] + fullRatio[1], kept, 12);
    }
}
