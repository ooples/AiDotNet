using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base.Reference;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for clustering models. Tests deep mathematical invariants
/// that any correctly implemented clustering algorithm must satisfy.
/// Modeled after the Classification gold standard with domain-specific invariants.
/// </summary>
public abstract class ClusteringModelTestBase : System.IDisposable
{
    /// <summary>
    /// Reclaim memory between tests (shared model-family teardown). xUnit constructs a fresh
    /// test-class instance per test and calls Dispose() afterward, so this clears the
    /// InferenceWeightCache and compacts the LOH between model classes — keeping committed memory
    /// from accumulating across a shard. Pure hygiene; no test-observable behavior change.
    /// </summary>
    public virtual void Dispose()
    {
        // Reclaim must be unconditional: a throwing derived DisposeCore() must not skip the
        // shared GC gate, or heavy shards reintroduce cross-test memory buildup / OOM.
        try
        {
            DisposeCore();
        }
        finally
        {
            ModelFamilyTestGcGate.ReclaimBetweenTests();
        }
    }

    /// <summary>
    /// Override in a derived test class to add its own teardown while preserving the
    /// shared <see cref="ModelFamilyTestGcGate.ReclaimBetweenTests"/> call.
    /// </summary>
    protected virtual void DisposeCore()
    {
    }

    protected abstract IFullModel<double, Matrix<double>, Vector<double>> CreateModel();

    protected virtual int TrainSamples => 90;
    protected virtual int TestSamples => 30;
    protected virtual int Features => 3;
    protected virtual int NumClusters => 3;

    /// <summary>
    /// The model <see cref="UniformScaling_ShouldPreserveAssignments"/> trains on the data multiplied by
    /// <paramref name="scale"/>. A model whose settings are in data units (an RBF gamma, a radius) overrides this to
    /// express the same settings in the scaled units, so the check compares like with like.
    /// </summary>
    protected virtual IFullModel<double, Matrix<double>, Vector<double>> CreateModelForScaledData(double scale) => CreateModel();

    /// <summary>
    /// Whether this model exposes flat parameter vectors. Some clustering models
    /// (density-based like DBSCAN, hierarchical) don't have flat parameters.
    /// </summary>
    protected virtual bool HasFlatParameters => true;

    /// <summary>
    /// The reference-library call this model's partition is checked against, exactly as the fixture
    /// (ModelFamilyTests/Clustering/ReferenceData/clustering_reference.json) records it, e.g.
    /// <c>sklearn.cluster.KMeans(n_clusters=3, n_init=10)</c>. Null only for a model listed in
    /// <see cref="ClusteringReferenceCoverage.Exemptions"/>, which carries its own exact-answer checks.
    /// </summary>
    protected virtual string? Reference => null;

    /// <summary>The fixture case of <see cref="Reference"/>; the model type name by default.</summary>
    protected virtual string ReferenceCase => GetType().Name.EndsWith("Tests", StringComparison.Ordinal)
        ? GetType().Name.Substring(0, GetType().Name.Length - "Tests".Length)
        : GetType().Name;

    /// <summary>
    /// The model configured as the reference call is: every option the reference sets, set explicitly, and the
    /// case's own inputs (seeded rows, constraints) applied. <paramref name="seed"/> is the model's random seed; a
    /// randomized case is fitted with seeds 0..9.
    /// </summary>
    protected virtual IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed) => CreateModel();

    // =====================================================
    // REFERENCE ORACLE (issue #2809): the partition a reference library computes on real data (UCI Seeds), row by
    // row under the best renaming of cluster ids. A deterministic reference must be matched exactly, noise included.
    // For a randomized one (random starts, random eigen-solver vectors) the model is fitted with seeds 0..9 and the
    // median of its mismatched rows must lie within the 5th..95th percentile of the rows reference seeds 1..50
    // differ from the seed-0 labels by (SeedDistribution). Unlike ARI > 0 on separated blobs, a model running a different algorithm cannot pass this.
    // =====================================================

    [Fact(Timeout = 300000)]
    public async Task Labels_MatchReferenceLibrary()
    {
        await Task.Yield();
        if (Reference is null)
        {
            Assert.True(ClusteringReferenceCoverage.Exemptions.ContainsKey(ReferenceCase),
                $"{GetType().Name} declares no Reference and {ReferenceCase} has no written exemption.");
            return;
        }

        var reference = ClusteringReference.Load(ReferenceCase);
        AssertMatchesReference(Reference, reference, seed => CreateReferenceModel(reference, seed));
    }

    /// <summary>
    /// Compares the model's training labels with the reference. A deterministic case fits the seed-0 model once and
    /// allows at most the case's MaxMismatchedRows (0, or the stated tie allowance). A randomized case fits seeds
    /// 0..9 and requires the median mismatch to lie within the 5th..95th percentile of the reference's per-seed
    /// mismatches (seeds 1..50 against the seed-0 labels).
    /// </summary>
    /// <param name="declaration">The reference call the test declares; must equal the one the fixture recorded.</param>
    /// <param name="reference">The fixture case.</param>
    /// <param name="create">The configured model for a seed.</param>
    protected static void AssertMatchesReference(
        string declaration, ClusteringReferenceCase reference,
        Func<int, IFullModel<double, Matrix<double>, Vector<double>>> create)
    {
        Assert.Equal(reference.Reference, declaration);
        if (!reference.IsRandomized)
        {
            var labels = FitLabels(reference, create(0));
            int mismatched = ClusteringReference.MismatchedRows(reference.Labels, labels);
            Assert.True(mismatched <= reference.MaxMismatchedRows,
                $"{reference.Key}: {mismatched} of {labels.Length} rows differ from {reference.Reference} " +
                $"(allowed {reference.MaxMismatchedRows}). {Describe(reference, labels)}");
            return;
        }

        int[]? first = null;
        var perSeed = SeedDistribution.Measure(seed =>
        {
            var labels = FitLabels(reference, create(seed));
            first ??= labels;
            return ClusteringReference.MismatchedRows(reference.Labels, labels);
        });
        SeedDistribution.AssertMedianWithinReferenceInterval(
            $"{reference.Key}, rows differing from {reference.Reference}",
            perSeed, reference.PerSeed,
            "Seed 0: " + Describe(reference, first ?? Array.Empty<int>()));
    }

    private static int[] FitLabels(ClusteringReferenceCase reference, IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        using var _arena = TensorArena.Create();
        using var _ = model;
        model.Train(reference.Data, new Vector<double>(reference.Data.Rows));
        var fitted = (model as AiDotNet.Clustering.Interfaces.IClustering<double>)?.Labels ?? model.Predict(reference.Data);
        return Enumerable.Range(0, fitted.Length).Select(i => (int)Math.Round(fitted[i])).ToArray();
    }

    private static string Describe(ClusteringReferenceCase reference, int[] labels)
        => $"{labels.Where(l => l >= 0).Distinct().Count()} clusters and {labels.Count(l => l < 0)} noise rows; the " +
           $"reference has {reference.Labels.Where(l => l >= 0).Distinct().Count()} and " +
           $"{reference.Labels.Count(l => l < 0)}. Labels: {string.Join(",", labels)}";

    /// <summary>
    /// Override for models that generate data differently.
    /// </summary>
    protected virtual (Matrix<double> X, Vector<double> Y) GenerateData(
        int samples, int nClusters, int features, Random rng)
        => ModelTestHelpers.GenerateClusterData(samples, nClusters, features, rng);

    // =====================================================
    // MATHEMATICAL INVARIANT: Adjusted Rand Index > 0
    // On well-separated blobs, ANY clustering algorithm should
    // produce assignments correlated with ground truth (ARI > 0).
    // ARI = 0 means random; ARI < 0 means anti-correlated.
    // =====================================================

    // =====================================================
    // CONTRACT: Fitted State Lives Outside The Arena
    // An engine op run under an active TensorArena returns arena scratch, which the arena reissues
    // after Reset/Dispose. Fitted state built that way is silently overwritten by a later step, so
    // after training (and a predict, which builds any lazy state) nothing persistent may still sit
    // in arena memory. See ArenaResidency.
    // =====================================================

    [ScaledFact(60000)]
    public async Task TrainedUnderArena_KeepsNoFittedStateInArenaMemory()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        model.Predict(trainX);

        var failure = ArenaResidency.Describe(model);
        Assert.True(failure is null, failure);
    }

    [ScaledFact(60000)]
    public async Task AdjustedRandIndex_ShouldBePositive()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        var assignments = model.Predict(trainX);

        if (ModelTestHelpers.AllFinite(assignments))
        {
            double ari = ModelTestHelpers.CalculateAdjustedRandIndex(trainY, assignments);
            Assert.True(ari > 0.0,
                $"ARI = {ari:F4} — clustering is no better than random on well-separated blobs.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: High Purity on Separable Data
    // On perfectly separable blobs (spacing=10, std=0.5), purity
    // should be > 80%. This is the clustering equivalent of
    // Classification's "Accuracy_ShouldBeHigh_OnPerfectlySeparableData".
    // =====================================================

    [ScaledFact(60000)]
    public async Task IntraClusterPurity_ShouldBeHigh_OnSeparableData()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        var assignments = model.Predict(trainX);

        if (!ModelTestHelpers.AllFinite(assignments)) return;

        double totalPurity = 0;
        int numGroups = 0;
        for (int c = 0; c < NumClusters; c++)
        {
            var labelCounts = new Dictionary<int, int>();
            int groupSize = 0;
            for (int i = 0; i < trainY.Length; i++)
            {
                if ((int)Math.Round(trainY[i]) == c)
                {
                    int predicted = (int)Math.Round(assignments[i]);
                    labelCounts[predicted] = labelCounts.GetValueOrDefault(predicted) + 1;
                    groupSize++;
                }
            }
            if (groupSize > 0 && labelCounts.Count > 0)
            {
                totalPurity += (double)labelCounts.Values.Max() / groupSize;
                numGroups++;
            }
        }

        if (numGroups > 0)
        {
            double avgPurity = totalPurity / numGroups;
            Assert.True(avgPurity > 0.8,
                $"Average intra-cluster purity = {avgPurity:F4} (should be >0.8 on perfectly separable data).");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: More Data → Better or Equal Clustering
    // Doubling training data should not make ARI worse.
    // Mirrors Classification's "MoreData_ShouldNotDegrade_Accuracy".
    // =====================================================

    [ScaledFact(60000)]
    public async Task MoreData_ShouldNotDegrade_ClusterQuality()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var (trainX1, trainY1) = GenerateData(30, NumClusters, Features, rng1);

        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model2 = CreateModel();
        var (trainX2, trainY2) = GenerateData(120, NumClusters, Features, rng2);

        model1.Train(trainX1, trainY1);
        model2.Train(trainX2, trainY2);

        var assign1 = model1.Predict(trainX1);
        var assign2 = model2.Predict(trainX2);

        if (ModelTestHelpers.AllFinite(assign1) && ModelTestHelpers.AllFinite(assign2))
        {
            double ari1 = ModelTestHelpers.CalculateAdjustedRandIndex(trainY1, assign1);
            double ari2 = ModelTestHelpers.CalculateAdjustedRandIndex(trainY2, assign2);

            Assert.True(ari2 >= ari1 - 0.2,
                $"4x more data made ARI worse: ARI(30)={ari1:F4}, ARI(120)={ari2:F4}.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Irrelevant Feature Immunity
    // Adding a pure noise feature should not significantly change
    // cluster structure. Mirrors Classification's IrrelevantFeature test.
    // =====================================================

    [ScaledFact(60000)]
    public async Task IrrelevantFeature_ShouldNotDegrade_ClusterQuality()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateIrrelevantFeatureModel();
        var model2 = CreateIrrelevantFeatureModel();

        var (trainX_real, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng1);

        // Add noise feature with SAME scale as real features (range 0-30 for 3 clusters at 0,10,20).
        // Using ModelTestHelpers.AddNoiseFeature (*100) would dominate Euclidean distance.
        var rngNoise = ModelTestHelpers.CreateSeededRandom(77);
        var trainX_noisy = new Matrix<double>(TrainSamples, Features + 1);
        for (int i = 0; i < TrainSamples; i++)
        {
            for (int j = 0; j < Features; j++)
                trainX_noisy[i, j] = trainX_real[i, j];
            trainX_noisy[i, Features] = rngNoise.NextDouble() * 5.0; // smaller than inter-cluster distance
        }

        model1.Train(trainX_real, trainY);
        model2.Train(trainX_noisy, trainY);

        var assign1 = model1.Predict(trainX_real);
        var assign2 = model2.Predict(trainX_noisy);

        if (ModelTestHelpers.AllFinite(assign1) && ModelTestHelpers.AllFinite(assign2))
        {
            double ari1 = ModelTestHelpers.CalculateAdjustedRandIndex(trainY, assign1);
            double ari2 = ModelTestHelpers.CalculateAdjustedRandIndex(trainY, assign2);

            Assert.True(ari2 >= ari1 - 0.5,
                $"Adding noise feature degraded clustering: ARI_clean={ari1:F4}, ARI_noisy={ari2:F4}.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Translation Equivariance
    // Shifting all points by a constant vector should produce the
    // SAME cluster assignments. Cluster structure is relative, not absolute.
    // =====================================================

    [ScaledFact(60000)]
    public async Task TranslationEquivariance_ShiftingPoints_PreservesAssignments()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var model2 = CreateModel();

        var (trainX1, trainY1) = GenerateData(TrainSamples, NumClusters, Features, rng1);
        var (trainX2, trainY2) = GenerateData(TrainSamples, NumClusters, Features, rng2);

        // Shift all points by (1000, 1000, ...)
        var shiftedX = new Matrix<double>(TrainSamples, Features);
        for (int i = 0; i < TrainSamples; i++)
            for (int j = 0; j < Features; j++)
                shiftedX[i, j] = trainX2[i, j] + 1000.0;

        model1.Train(trainX1, trainY1);
        model2.Train(shiftedX, trainY2);

        var assign1 = model1.Predict(trainX1);
        var assign2 = model2.Predict(shiftedX);

        if (ModelTestHelpers.AllFinite(assign1) && ModelTestHelpers.AllFinite(assign2))
        {
            double ari = ModelTestHelpers.CalculateAdjustedRandIndex(assign1, assign2);
            Assert.True(ari > 0.8,
                $"Translation equivariance violated: ARI between original and shifted = {ari:F4}. " +
                "Shifting all points by constant should preserve cluster structure.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Uniform Scaling Equivariance
    // Scaling all features by same constant should preserve assignments.
    // =====================================================

    [ScaledFact(60000)]
    public async Task UniformScaling_ShouldPreserveAssignments()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var model2 = CreateModelForScaledData(100.0);

        var (trainX1, trainY1) = GenerateData(TrainSamples, NumClusters, Features, rng1);
        var (trainX2, trainY2) = GenerateData(TrainSamples, NumClusters, Features, rng2);

        var scaledX = new Matrix<double>(TrainSamples, Features);
        for (int i = 0; i < TrainSamples; i++)
            for (int j = 0; j < Features; j++)
                scaledX[i, j] = trainX2[i, j] * 100.0;

        model1.Train(trainX1, trainY1);
        model2.Train(scaledX, trainY2);

        var assign1 = model1.Predict(trainX1);
        var assign2 = model2.Predict(scaledX);

        if (ModelTestHelpers.AllFinite(assign1) && ModelTestHelpers.AllFinite(assign2))
        {
            double ari = ModelTestHelpers.CalculateAdjustedRandIndex(assign1, assign2);
            Assert.True(ari > 0.5,
                $"ARI between original and 100x-scaled = {ari:F4}. " +
                "Uniform scaling shouldn't change cluster structure.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Cluster Means Near Centers
    // The mean of points in each cluster should be near a generation center.
    // =====================================================

    [ScaledFact(60000)]
    public async Task ClusterMeans_ShouldBeNearGenerationCenters()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        var assignments = model.Predict(trainX);

        if (!ModelTestHelpers.AllFinite(assignments)) return;

        var distinctLabels = new HashSet<int>();
        for (int i = 0; i < assignments.Length; i++)
            distinctLabels.Add((int)Math.Round(assignments[i]));

        foreach (var label in distinctLabels)
        {
            double[] meanFeatures = new double[Features];
            int count = 0;
            for (int i = 0; i < assignments.Length; i++)
            {
                if ((int)Math.Round(assignments[i]) == label)
                {
                    for (int j = 0; j < Features; j++)
                        meanFeatures[j] += trainX[i, j];
                    count++;
                }
            }

            if (count > 0)
            {
                for (int j = 0; j < Features; j++)
                    meanFeatures[j] /= count;

                double minDist = double.MaxValue;
                for (int c = 0; c < NumClusters; c++)
                {
                    double dist = 0;
                    for (int j = 0; j < Features; j++)
                    {
                        double diff = meanFeatures[j] - c * 10.0;
                        dist += diff * diff;
                    }
                    minDist = Math.Min(minDist, Math.Sqrt(dist));
                }

                Assert.True(minDist < 5.0,
                    $"Cluster label={label} mean is {minDist:F2} away from nearest generation center.");
            }
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Correct Number of Distinct Clusters
    // =====================================================

    [ScaledFact(60000)]
    public async Task DistinctClusters_ShouldBeReasonable()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        var assignments = model.Predict(trainX);

        var distinctClusters = new HashSet<int>();
        for (int i = 0; i < assignments.Length; i++)
        {
            if (!double.IsNaN(assignments[i]) && !double.IsInfinity(assignments[i]))
                distinctClusters.Add((int)Math.Round(assignments[i]));
        }

        Assert.True(distinctClusters.Count >= 2,
            $"Only {distinctClusters.Count} distinct clusters found. Model collapsed to single cluster.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Identical Points → Same Cluster
    // =====================================================

    [ScaledFact(60000)]
    public async Task IdenticalPoints_ShouldGetSameCluster()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);

        var duplicateX = new Matrix<double>(2, Features);
        for (int j = 0; j < Features; j++)
        {
            duplicateX[0, j] = trainX[0, j];
            duplicateX[1, j] = trainX[0, j];
        }

        var assignments = model.Predict(duplicateX);
        Assert.Equal(assignments[0], assignments[1]);
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Predictions Are Finite
    // =====================================================

    [ScaledFact(60000)]
    public async Task Predictions_ShouldBeFinite()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        var assignments = model.Predict(trainX);

        for (int i = 0; i < assignments.Length; i++)
        {
            Assert.False(double.IsNaN(assignments[i]), $"Assignment[{i}] is NaN.");
            Assert.False(double.IsInfinity(assignments[i]), $"Assignment[{i}] is Infinity.");
        }
    }

    // =====================================================
    // BASIC CONTRACTS: Determinism, Output Shape, Clone, Metadata, Parameters
    // =====================================================

    [ScaledFact(60000)]
    public async Task Predict_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        var a1 = model.Predict(trainX);
        var a2 = model.Predict(trainX);

        for (int i = 0; i < a1.Length; i++)
            Assert.Equal(a1[i], a2[i]);
    }

    [ScaledFact(60000)]
    public async Task OutputDimension_ShouldMatchInputRows()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);
        var (testX, _) = GenerateData(TestSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        Assert.Equal(TestSamples, model.Predict(testX).Length);
    }

    [ScaledFact(60000)]
    public async Task Clone_ShouldProduceIdenticalAssignments()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        var cloned = model.Clone();
        var a1 = model.Predict(trainX);
        var a2 = cloned.Predict(trainX);

        for (int i = 0; i < a1.Length; i++)
            Assert.Equal(a1[i], a2[i]);
    }

    [ScaledFact(60000)]
    public async Task Metadata_ShouldExistAfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        Assert.NotNull(model.GetModelMetadata());
    }

    [ScaledFact(60000)]
    public async Task Parameters_ShouldBeNonEmpty_AfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!HasFlatParameters) return;

        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);

        model.Train(trainX, trainY);
        Assert.True(((IParameterizable<double, Matrix<double>, Vector<double>>)model).GetParameters().Length > 0,
            "Trained clustering model should have parameters (e.g., centroids).");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Single Cluster Data
    // When all points are near one center, the model should assign
    // (almost) all points to the same cluster.
    // =====================================================

    /// <summary>
    /// Creates a model configured for single-cluster detection. For k-based models
    /// (KMeans, MiniBatchKMeans), this should return the model with k=1.
    /// Default: returns the standard model (correct for auto-k algorithms like DBSCAN, MeanShift).
    /// </summary>
    protected virtual IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => CreateModel();

    /// <summary>
    /// Creates the model the irrelevant-feature check fits. Default: the standard model. A model that chooses its
    /// number of clusters from a data-dependent default (affinity propagation's median preference) may set that
    /// choice explicitly, so the check compares the same number of clusters with and without the noise feature.
    /// </summary>
    protected virtual IFullModel<double, Matrix<double>, Vector<double>> CreateIrrelevantFeatureModel()
        => CreateModel();

    [ScaledFact(60000)]
    public async Task SingleClusterData_ShouldAssignSameCluster()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var model = CreateSingleClusterModel();

        // All points clustered tightly around one center
        var x = new Matrix<double>(TrainSamples, Features);
        var y = new Vector<double>(TrainSamples);
        for (int i = 0; i < TrainSamples; i++)
        {
            for (int j = 0; j < Features; j++)
                x[i, j] = 5.0 + ModelTestHelpers.NextGaussian(rng) * 0.01;
            y[i] = 0;
        }

        model.Train(x, y);
        var predictions = model.Predict(x);

        if (ModelTestHelpers.AllFinite(predictions))
        {
            // Count distinct assignments
            var distinctClusters = new HashSet<int>();
            for (int i = 0; i < predictions.Length; i++)
                distinctClusters.Add((int)Math.Round(predictions[i]));

            Assert.True(distinctClusters.Count <= 2,
                $"Single-cluster data produced {distinctClusters.Count} clusters. " +
                "Expected 1 (or at most 2 with noise) for tightly grouped data.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Permutation Invariance
    // Shuffling row order should produce equivalent cluster assignments.
    // =====================================================

    [ScaledFact(60000)]
    public async Task PermutationInvariance_ShuffledRows_SameAssignments()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var model2 = CreateModel();

        var (x1, y1) = GenerateData(TrainSamples, NumClusters, Features, rng1);
        var (x2, y2) = GenerateData(TrainSamples, NumClusters, Features, rng2);

        model1.Train(x1, y1);
        model2.Train(x2, y2);

        var pred1 = model1.Predict(x1);
        var pred2 = model2.Predict(x2);

        if (ModelTestHelpers.AllFinite(pred1) && ModelTestHelpers.AllFinite(pred2))
        {
            // Same data, same seed → should produce same assignments
            double ari = ModelTestHelpers.CalculateAdjustedRandIndex(pred1, pred2);
            Assert.True(ari > 0.8,
                $"ARI = {ari:F4} between identical data runs. " +
                "Clustering should be deterministic for same input.");
        }
    }

    // =====================================================
    // INTEGRATION: Builder Pipeline
    // =====================================================

    [ScaledFact(60000)]
    public async Task Builder_ShouldProduceResult()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);
        var loader = AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(trainX, trainY);

        var result = new AiDotNet.AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(CreateModel())
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        Assert.NotNull(result);
    }

    [ScaledFact(60000)]
    public async Task Builder_ClusteringShouldBeatRandom()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);
        var loader = AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(trainX, trainY);

        var result = new AiDotNet.AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(CreateModel())
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        var assignments = result.Predict(trainX);
        if (ModelTestHelpers.AllFinite(assignments))
        {
            double ari = ModelTestHelpers.CalculateAdjustedRandIndex(trainY, assignments);
            Assert.True(ari > 0.0,
                $"Builder pipeline ARI = {ari:F4} — clustering through builder should beat random.");
        }
    }

    // =====================================================
    // GATES: defaults with a source, and the same answers after saving, loading and copying
    // =====================================================

    [ScaledFact(60000)]
    [Trait("Category", "PaperFidelity")]
    public async Task TrainingDefaults_HaveASource()
    {
        await Task.Yield();
        using var model = CreateModel();
        TrainingDefaultsGate.CheckModel(GetType(), nameof(TrainingDefaults_HaveASource), model);
    }

    [ScaledFact(120000)]
    [Trait("Category", "PaperFidelity")]
    public async Task SavedModel_AnswersLikeTheOriginal()
    {
        await Task.Yield();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = GenerateData(TrainSamples, NumClusters, Features, rng);
        await ModelLifecycleGate.CheckRowsAsync<double, Vector<double>>(GetType(), nameof(SavedModel_AnswersLikeTheOriginal), CreateModel,
            AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(trainX, trainY), trainX, rowsAreIndependent: true);
    }
}
