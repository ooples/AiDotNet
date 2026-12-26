using System;
using System.Linq;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Clustering;

/// <summary>
/// Hierarchical and spectral clustering predict a training row as the label the fit gave it (issues #2801, #2802) and
/// any other row as its nearest center. "Training row" means the rows as they were fitted, not the caller's matrix.
/// </summary>
public class TrainingLabelPredictionTests
{
    private static Matrix<double> TwoGroups() => new(new double[,] { { 0 }, { 1 }, { 10 }, { 11 } });

    [Fact]
    public void Agglomerative_EditingTheTrainingMatrixAfterTheFit_PredictsTheEditedRowFromItsCurrentValue()
    {
        var x = TwoGroups();
        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 2 });
        model.Train(x);
        var fitted = model.Predict(x);
        Assert.NotEqual(fitted[0], fitted[2]);

        x[0, 0] = 10.0;
        var afterEdit = model.Predict(x);

        // Row 0 now holds 10, a fitted row of the right-hand group, so it takes that group's label.
        Assert.Equal(fitted[2], afterEdit[0]);
        Assert.Equal(fitted[1], afterEdit[1]);
        Assert.Equal(fitted[2], afterEdit[2]);
        Assert.Equal(fitted[3], afterEdit[3]);
    }

    [Fact]
    public void Spectral_EditingTheTrainingMatrixAfterTheFit_PredictsTheEditedRowFromItsCurrentValue()
    {
        var x = TwoGroups();
        var model = new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 2, Seed = 42 });
        model.Train(x);
        var fitted = model.Predict(x);
        Assert.NotEqual(fitted[0], fitted[2]);

        x[0, 0] = 10.0;
        var afterEdit = model.Predict(x);

        Assert.Equal(fitted[2], afterEdit[0]);
    }

    [Fact]
    public void FirstEqualRows_FindsTheFirstRowWithExactlyTheseValues()
    {
        var y = new Matrix<double>(new double[,] { { 1, 0 }, { 1e-170, 2 }, { 2e-170, 2 }, { 1, 0 }, { 0, double.PositiveInfinity } });
        var x = new Matrix<double>(new double[,] { { 1, -0.0 }, { 2e-170, 2 }, { 3e-170, 2 }, { 0, 1 }, { -0.0, double.PositiveInfinity } });
        Assert.Equal(new[] { 0, 2, -1, -1, 4 }, ClusteringTensorOps.FirstEqualRows(x, y));
        Assert.Equal(new[] { -1, -1, -1, -1, -1 }, ClusteringTensorOps.FirstEqualRows(x, new Matrix<double>(0, 2)));
        Assert.Empty(ClusteringTensorOps.FirstEqualRows(new Matrix<double>(0, 2), y));
    }

    /// <summary>The two rows are the same number as a double.</summary>
    [Fact]
    public void FirstEqualRows_KeepsDecimalRowsApartThatDifferBelowDoublePrecision()
    {
        var rows = new Matrix<decimal>(new[,] { { 9007199254740992m }, { 9007199254740993m } });
        Assert.Equal(new[] { 0, 1 }, ClusteringTensorOps.FirstEqualRows(rows, rows));
    }

    /// <summary>
    /// Single linkage joins 1 to 10 and leaves -2 alone, while 1 is nearer to -2 than to the center of its own cluster. The
    /// rows are so small that the square of every difference is zero.
    /// </summary>
    [Fact]
    public void Agglomerative_RowsWhoseSquaredDistancesAreZero_KeepTheirFittedLabels()
    {
        var x = new Matrix<double>(11, 1);
        double[] rows = { 2, 1, 3, 4, 5, 6, 7, 8, 9, 10, -2 };
        for (int i = 0; i < rows.Length; i++) x[i, 0] = rows[i] * 1e-170;
        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double>
        {
            NumClusters = 2, Linkage = LinkageMethod.Single, DistanceMetric = new ManhattanDistance<double>(),
        });
        model.Train(x);
        var fitted = Assert.IsType<Vector<double>>(model.Labels).ToArray();
        Assert.All(fitted.Take(10), label => Assert.Equal(fitted[0], label));
        Assert.NotEqual(fitted[0], fitted[10]);

        Assert.Equal(fitted, model.Predict(x).ToArray());
    }
}
