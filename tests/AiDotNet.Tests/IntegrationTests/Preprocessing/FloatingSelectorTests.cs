using System;
using System.Linq;
using AiDotNet.Preprocessing.FeatureSelection;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Preprocessing;

/// <summary>Selectors that remove features down to a number, and the pick of one feature per group.</summary>
public class FloatingSelectorTests
{
    /// <summary>Every column is the target times a factor, so all of them score the same.</summary>
    private static (Matrix<double> X, Vector<double> Y) EqualColumns(int columns)
    {
        var x = new Matrix<double>(6, columns);
        var y = new Vector<double>(6);
        for (int i = 0; i < 6; i++)
        {
            y[i] = i;
            for (int j = 0; j < columns; j++) x[i, j] = i * (j + 1);
        }

        return (x, y);
    }

    /// <summary>It used to put every removed feature back, and to stop with too many when it ran out of iterations.</summary>
    [Theory]
    [InlineData(2, 1, 100)]
    [InlineData(5, 2, 100)]
    [InlineData(5, 2, 0)]
    [InlineData(130, 3, 100)]
    public void Sbfs_KeepsTheRequestedNumberOfFeatures(int columns, int kept, int maxIterations)
    {
        var (x, y) = EqualColumns(columns);
        var selector = new SBFS<double>(kept, maxIterations);
        selector.Fit(x, y);
        Assert.Equal(kept, selector.SelectedIndices?.Length);
        Assert.Equal(kept, selector.Transform(x).Columns);
    }

    [Fact]
    public void BestPerGroup_ComparesDecimalsExactly_AndPrefersNumbersToNaN()
    {
        // The two scores of the first group are the same double.
        var scores = new Tensor<decimal>(new[] { 5e15m, 5e15m + 0.1m, 1m }, new[] { 3 });
        Assert.Equal(new[] { 1, 2 }, FeatureScoringTensorOps.BestPerGroup(scores, new[] { 0, 0, 1 }, 2));

        var withNaN = new Tensor<double>(new[] { double.NaN, -1.0, -2.0 }, new[] { 3 });
        Assert.Equal(new[] { 1 }, FeatureScoringTensorOps.BestPerGroup(withNaN, new[] { 0, 0, 0 }, 1));
    }
}
