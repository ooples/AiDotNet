using System;
using System.Linq;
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
    public void RowLookup_FindsTheFirstEqualRow()
    {
        var stored = new Matrix<double>(new double[,] { { 1, 2 }, { 2, 1 }, { 1, 2 }, { 0.0, 5 }, { 1e300, -1e-300 } });
        var queries = new Matrix<double>(new double[,]
        {
            { 2, 1 }, { 1, 2 }, { -0.0, 5 }, { 1e300, -1e-300 }, { 1, 2 + 1e-15 }, { 5, 0 }, { double.NaN, 2 },
        });
        Assert.Equal(new[] { 1, 0, 3, 4, -1, -1, -1 }, RowLookup.Of(stored).Find(queries));
        Assert.Equal(new[] { -1 }, RowLookup.Of(new Matrix<double>(0, 2)).Find(new Matrix<double>(1, 2)));
    }

    [Fact]
    public void RowLookup_AgreesWithAFullSearch()
    {
        // Few distinct values, so most queries have several equal stored rows.
        var random = new Random(7);
        var stored = new Matrix<float>(300, 3);
        var queries = new Matrix<float>(200, 3);
        for (int i = 0; i < 300; i++) for (int j = 0; j < 3; j++) stored[i, j] = random.Next(5) / 3f;
        for (int i = 0; i < 200; i++) for (int j = 0; j < 3; j++) queries[i, j] = random.Next(6) / 3f;

        var expected = Enumerable.Range(0, 200).Select(q =>
        {
            for (int row = 0; row < 300; row++)
            {
                if (Enumerable.Range(0, 3).All(j => stored[row, j] == queries[q, j])) return row;
            }

            return -1;
        }).ToArray();
        Assert.Contains(-1, expected);
        Assert.Equal(expected, RowLookup.Of(stored).Find(queries));
    }
}
