using AiDotNet.Interfaces;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class CLIQUETests : ClusteringModelTestBase
{
    // CLIQUE labels a point by the dense units of the full space when there are any (as pyclustering does); its clusters in
    // lower subspaces then stay in SubspaceClusters. A full-space unit must hold DensityThreshold * n points, so with the
    // family's 90 points the grid is set coarse enough that each cluster fills its full-space units, also when
    // an extra noise feature splits them: 3 intervals per dimension and 5% of the points per unit.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new CLIQUE<double>(new CLIQUEOptions<double>
        {
            NumIntervals = 3,
            DensityThreshold = 0.05
        });

    // Single-cluster data (90 points, std=0.01): 2 intervals per dimension put about 11 points in each of the
    // 8 full-space units around the center, so all of them are dense and connected.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new CLIQUE<double>(new CLIQUEOptions<double>
        {
            NumIntervals = 2,
            DensityThreshold = 0.05
        });

    protected override string Reference => "pyclustering.cluster.clique.clique(data, amount_intervals=10, density_threshold=3)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 10, MinPoints = 4 });

    /// <summary>
    /// Two groups in the first two columns, and a third column that spreads both evenly over its 10 intervals. A unit needs 6 of
    /// the 60 rows; in all three columns each holds 3, so the clusters lie in the first two (Agrawal et al. 1998: clusters in
    /// the subspaces of maximum dimensionality). Every row was called noise before.
    /// </summary>
    [Fact]
    public void WithoutADenseUnitInAllColumns_TheDeepestSubspaceLabelsTheRows()
    {
        var x = new Matrix<double>(60, 3);
        for (int i = 0; i < 60; i++)
        {
            x[i, 0] = x[i, 1] = i < 30 ? 0 : 10;
            x[i, 2] = i % 10;
        }

        var model = new CLIQUE<double>(new CLIQUEOptions<double>());
        model.Train(x);

        Assert.Equal(2, model.NumClusters);
        var fresh = new Matrix<double>(new double[,] { { 0, 0, 4 }, { 10, 10, 7 }, { 0, 10, 4 } });
        foreach (var fitted in new[] { model, (CLIQUE<double>)model.Clone() })
        {
            var labels = fitted.Predict(x.Clone());
            for (int i = 0; i < 60; i++) Assert.Equal(labels[i < 30 ? 0 : 30], labels[i]);
            Assert.True(labels[0] >= 0 && labels[30] >= 0 && labels[0] != labels[30]);
            var answers = fitted.Predict(fresh);
            Assert.Equal(new[] { labels[0], labels[30], -1.0 }, answers.ToArray());
        }
    }

    [Fact]
    public void Predict_HandlesEmptyClusterLabelsAndZeroLabelDimensionsWithoutCrashing()
    {
        var x = new Matrix<double>(60, 3);
        for (int i = 0; i < 60; i++)
        {
            x[i, 0] = x[i, 1] = i < 30 ? 0 : 10;
            x[i, 2] = i % 10;
        }

        var model = new CLIQUE<double>(new CLIQUEOptions<double>());
        model.Train(x);

        // Simulate a deserialized model where _clusterLabels is empty and _labelDimensions defaulted to 0
        var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        typeof(CLIQUE<double>).GetField("_clusterLabels", flags)?.SetValue(model, Array.Empty<int>());
        typeof(CLIQUE<double>).GetField("_labelDimensions", flags)?.SetValue(model, 0);

        var fresh = new Matrix<double>(new double[,] { { 0, 0, 4 }, { 10, 10, 7 }, { 0, 10, 4 } });
        var answers = model.Predict(fresh).ToArray();
        Assert.True(answers[0] >= 0 && answers[1] >= 0 && answers[0] != answers[1]);
        Assert.Equal(-1.0, answers[2]);
    }
}
