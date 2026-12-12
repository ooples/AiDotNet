using System;
using AiDotNet.Clustering.Base;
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
    public void NearestRowIndices_MatchesTheFullDistanceArgMinAcrossBlockBoundaries()
    {
        var random = new Random(7);
        var x = new Matrix<double>(37, 3);
        var y = new Matrix<double>(11, 3);
        for (int i = 0; i < x.Rows; i++) for (int j = 0; j < 3; j++) x[i, j] = random.NextDouble() * 10;
        for (int i = 0; i < y.Rows; i++) for (int j = 0; j < 3; j++) y[i, j] = random.NextDouble() * 10;
        // A tie: query row 5 is equidistant from training rows 2 and 4 only if they coincide, so make them coincide.
        for (int j = 0; j < 3; j++) y[4, j] = y[2, j];
        for (int j = 0; j < 3; j++) x[5, j] = y[2, j];

        var expected = ClusteringTensorOps.ArgMinRows(ClusteringTensorOps.Distances(x, y));
        // 33 elements per block = one query row (11 x 3) per block; 100 = three rows per block, with a ragged last block.
        foreach (int blockElements in new[] { 1, 33, 100, 1 << 22 })
        {
            Assert.Equal(expected, ClusteringTensorOps.NearestRowIndices(x, y, blockElements));
        }

        Assert.Equal(2, expected[5]);
    }
}
