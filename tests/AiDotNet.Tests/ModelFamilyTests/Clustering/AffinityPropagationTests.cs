using AiDotNet.Interfaces;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class AffinityPropagationTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new AffinityPropagation<double>(new AffinityPropagationOptions<double>
        {
            // No explicit preference — auto-computed from median similarity
            // works better after normalization
            Damping = 0.9,
            MaxIterations = 500
        });

    // For single-cluster data: with tightly grouped points, median similarity is high
    // and every point looks like a potential exemplar, producing too many clusters.
    // Per Frey & Dueck 2007, use a very low preference (minimum similarity) to
    // encourage fewer exemplars. Also increase damping for convergence stability.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new AffinityPropagation<double>(new AffinityPropagationOptions<double>
        {
            Preference = -100.0, // Strong penalty for being an exemplar → fewer clusters
            Damping = 0.95,
            MaxIterations = 500
        });

    // The median preference is data-dependent: with the uniform noise column, scikit-learn's AffinityPropagation
    // (damping 0.9, on the standardized rows) finds 8 exemplars (ARI 0.4654) where it finds 3 without it, and AiDotNet
    // matches that since the merge was removed (#2823). A fixed preference of -50 gives scikit-learn 3 exemplars
    // and ARI 1.0 on both, so the check compares the same clustering with and without the irrelevant feature.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateIrrelevantFeatureModel()
        => new AffinityPropagation<double>(new AffinityPropagationOptions<double>
        {
            Preference = -50.0,
            Damping = 0.9,
            MaxIterations = 500
        });

    protected override string Reference => "sklearn.cluster.AffinityPropagation(damping=0.5, max_iter=200, convergence_iter=15)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new AffinityPropagation<double>(new AffinityPropagationOptions<double>
        {
            Damping = 0.5, MaxIterations = 200, ConvergenceIterations = 15
        });
}
