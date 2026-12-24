using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// Affinity Propagation clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Affinity Propagation identifies exemplars (cluster centers) by passing messages
/// between data points. It doesn't require specifying the number of clusters.
/// </para>
/// <para>
/// The algorithm maintains two types of messages:
/// - Responsibility r(i,k): How well-suited point k is to serve as exemplar for i
/// - Availability a(i,k): How appropriate it would be for i to choose k as its exemplar
/// </para>
/// <para><b>For Beginners:</b> Affinity Propagation works like a democratic election.
///
/// Each point sends two types of messages:
/// 1. "I think you should be my representative" (responsibility)
/// 2. "I'm available to be your representative" (availability)
///
/// The algorithm iterates until consensus:
/// - Some points emerge as exemplars (elected representatives)
/// - Other points choose their nearest exemplar
/// - Each exemplar defines a cluster
///
/// Benefits:
/// - Automatically finds the number of clusters
/// - Exemplars are actual data points
/// - Works well with any similarity measure
/// </para>
/// <para>
/// The results are those of scikit-learn's AffinityPropagation. Columns with larger numbers count more, so scale them first
/// (<c>ConfigurePreprocessing</c>) if they have different units.
/// </para>
/// <para><b>Privacy:</b> the exemplars are training rows and are part of a saved file. The similarity matrix is left out
/// unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AffinityPropagation&lt;double&gt;(new AffinityPropagationOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Clustering by Passing Messages Between Data Points", "https://doi.org/10.1126/science.1136800", Year = 2007, Authors = "Brendan J. Frey, Delbert Dueck")]
public partial class AffinityPropagation<T> : ClusteringBase<T>, ITrainingNoticeSource
{
    private readonly AffinityPropagationOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private int[]? _exemplarIndices;
    [AiDotNet.Attributes.TrainingRows]
    private Matrix<T>? _similarityMatrix;
    private int _numIterations;
    private bool _notConverged;

    // Only in files of older versions, which scaled the rows before the fit.
    private Vector<T>? _featureMeans;
    private Vector<T>? _featureStds;
    private Matrix<T>? _standardizedExemplars;

    /// <summary>
    /// Initializes a new AffinityPropagation instance.
    /// </summary>
    /// <param name="options">The affinity propagation options.</param>
    public AffinityPropagation(AffinityPropagationOptions<T>? options = null)
        : base(options ??= new AffinityPropagationOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the indices of exemplar points.
    /// </summary>
    public int[]? ExemplarIndices => _exemplarIndices;

    /// <summary>
    /// Gets the similarity matrix.
    /// It is null after loading from a file, unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set.
    /// </summary>
    public Matrix<T>? SimilarityMatrix => _similarityMatrix;

    /// <summary>
    /// Gets how often the messages were exchanged.
    /// </summary>
    public int NumIterations => _numIterations;

    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => !_notConverged
        ? Array.Empty<string>()
        : new[]
        {
            $"AffinityPropagation did not converge in {_numIterations} iterations. " + (NumClusters == 0
                ? "It found no exemplars, so every label is -1. "
                : "The exemplars and labels may be poor. ") +
            "Increase MaxIterations or Damping, or change Preference."
        };

    /// <inheritdoc />
    private protected override void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        ClearInOlderFiles(state, "AffinityPropagation._numIterations", () => _numIterations = 0);
        state.ResetWhenAbsent("AffinityPropagation._notConverged", () => _notConverged = false);
        state.ResetWhenAbsent("AffinityPropagation._featureMeans", () => _featureMeans = null);
        state.ResetWhenAbsent("AffinityPropagation._featureStds", () => _featureStds = null);
        state.ResetWhenAbsent("AffinityPropagation._standardizedExemplars", () => _standardizedExemplars = null);
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (AffinityPropagation<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override bool ColumnsAreFeatures => _options.AffinityType != AffinityPropagationAffinityType.Precomputed;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows;
        ValidateFit(x);
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        NumFeatures = x.Columns;

        double[] similarity = Similarities(x, rows);
        double[] preferences = Preferences(similarity, n);
        for (int i = 0; i < n; i++) similarity[i * n + i] = preferences[i];
        _similarityMatrix = HostDoubles.ToMatrix<T>(similarity, n, n);
        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        int[] exemplars;
        int[] labels;
        _numIterations = 0;
        _notConverged = false;
        (_featureMeans, _featureStds, _standardizedExemplars) = (null, null, null);
        if (AllEqual(similarity, preferences, n))
        {
            // Nothing tells the rows apart: each is its own cluster, or they are one.
            bool each = n == 1 || preferences[0] > similarity[n - 1];
            exemplars = each ? Enumerable.Range(0, n).ToArray() : new[] { 0 };
            labels = each ? Enumerable.Range(0, n).ToArray() : new int[n];
        }
        else
        {
            // Noise in the last digits, so that rows with equal similarities do not swap roles for ever.
            for (int i = 0; i < similarity.Length; i++)
            {
                similarity[i] += (MachineEpsilon * similarity[i] + SmallestNormal * 100) * random.NextGaussian();
            }

            exemplars = PassMessages(similarity, n);
            labels = exemplars.Length == 0 ? Enumerable.Repeat(-1, n).ToArray() : Refine(similarity, n, ref exemplars);
        }

        // The exemplars are the clusters: their number follows from the preference (Frey and Dueck 2007).
        _exemplarIndices = exemplars;
        NumClusters = exemplars.Length;
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        ClusterCenters = ClusteringTensorOps.SelectRows(x, exemplars);
        IsTrained = true;
    }

    private const double MachineEpsilon = 2.220446049250313e-16;
    private const double SmallestNormal = 2.2250738585072014e-308;

    private void ValidateFit(Matrix<T> x)
    {
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("Affinity propagation needs at least one row and one column.");
        if (!ColumnsAreFeatures && x.Rows != x.Columns)
        {
            throw new ArgumentException($"A precomputed similarity matrix must be square, not {x.Rows}x{x.Columns}.");
        }

        if (!(_options.Damping >= 0.5 && _options.Damping < 1))
        {
            throw new ArgumentException($"Damping must be at least 0.5 and below 1, not {_options.Damping}.");
        }

        if (_options.MaxIterations < 1) throw new ArgumentException($"MaxIterations must be at least 1, not {_options.MaxIterations}.");
        if (_options.ConvergenceIterations < 1)
        {
            throw new ArgumentException($"ConvergenceIterations must be at least 1, not {_options.ConvergenceIterations}.");
        }

        if (_options.Preference is { } preference && (double.IsNaN(preference) || double.IsInfinity(preference)))
        {
            throw new ArgumentException($"Preference must be a finite number, not {preference}.");
        }

        if (_options.Preferences is not { } each) return;
        if (_options.Preference is not null) throw new ArgumentException("Set Preference or Preferences, not both.");
        if (each.Length != x.Rows) throw new ArgumentException($"Preferences has {each.Length} values for {x.Rows} rows.");
    }

    // The given similarities, or minus the squared distance between each two rows.
    private double[] Similarities(Matrix<T> x, double[] rows)
    {
        if (!ColumnsAreFeatures) return (double[])rows.Clone();
        var similarity = ClusterRowDistances.AllPairs(x, rows, _options.DistanceMetric);
        for (int i = 0; i < similarity.Length; i++) similarity[i] = -(similarity[i] * similarity[i]);
        return similarity;
    }

    private double[] Preferences(double[] similarity, int n)
    {
        if (_options.Preferences is { } given)
        {
            var values = HostDoubles.Of(given);
            HostDoubles.RequireFinite(values, "Preferences contains NaN or Infinity values.");
            return values;
        }

        if (_options.Preference is { } preference) return Enumerable.Repeat(preference, n).ToArray();
        var sorted = (double[])similarity.Clone();
        Array.Sort(sorted);
        int middle = sorted.Length / 2;
        double median = sorted.Length % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
        return Enumerable.Repeat(median, n).ToArray();
    }

    private static bool AllEqual(double[] similarity, double[] preferences, int n)
    {
        if (n == 1) return true;
        double first = similarity[1];
        for (int i = 0; i < n; i++)
        {
            if (preferences[i] != preferences[0]) return false;
            for (int j = 0; j < n; j++)
            {
                if (i != j && similarity[i * n + j] != first) return false;
            }
        }

        return true;
    }

    // Exchanges responsibilities and availabilities until the exemplars stay the same, and returns them.
    private int[] PassMessages(double[] similarity, int n)
    {
        var responsibility = new double[n * n];
        var availability = new double[n * n];
        var support = new double[n];
        var isExemplar = new bool[n];
        var changed = new int[n];
        double damping = _options.Damping;
        _notConverged = true;
        for (int iteration = 0; iteration < _options.MaxIterations && _notConverged; iteration++)
        {
            Parallel.For(0, n, i => UpdateResponsibilities(similarity, availability, responsibility, i, n, damping));

            // What each candidate collects: the positive responsibilities of the others and its own responsibility.
            Array.Clear(support, 0, n);
            for (int i = 0; i < n; i++)
            {
                for (int k = 0; k < n; k++)
                {
                    double value = responsibility[i * n + k];
                    support[k] += i == k ? value : Math.Max(value, 0);
                }
            }

            Parallel.For(0, n, i =>
            {
                for (int k = i * n, column = 0; column < n; column++, k++)
                {
                    double own = responsibility[k];
                    double fresh = column == i ? support[column] - own : Math.Min(0, support[column] - Math.Max(own, 0));
                    availability[k] = damping * availability[k] + (1 - damping) * fresh;
                }
            });

            // Converged once every row has kept its role for ConvergenceIterations iterations and an exemplar exists.
            bool any = false, stable = true;
            for (int i = 0; i < n; i++)
            {
                bool now = availability[i * n + i] + responsibility[i * n + i] > 0;
                if (iteration == 0 || now != isExemplar[i]) changed[i] = iteration;
                isExemplar[i] = now;
                any |= now;
                stable &= iteration - changed[i] + 1 >= _options.ConvergenceIterations;
            }

            _numIterations = iteration + 1;
            _notConverged = !(stable && any && iteration >= _options.ConvergenceIterations);
        }

        return Enumerable.Range(0, n).Where(i => isExemplar[i]).ToArray();
    }

    // Row i: how well candidate k suits it, compared with the best other candidate.
    internal static void UpdateResponsibilities(
        double[] similarity, double[] availability, double[] responsibility, int i, int n, double damping)
    {
        double best = double.NegativeInfinity, second = double.NegativeInfinity;
        int bestAt = -1, start = i * n;
        for (int k = 0; k < n; k++)
        {
            double value = availability[start + k] + similarity[start + k];
            if (value > best)
            {
                second = best;
                best = value;
                bestAt = k;
            }
            else if (value > second)
            {
                second = value;
            }
        }

        for (int k = 0; k < n; k++)
        {
            double fresh = similarity[start + k] - (k == bestAt ? second : best);
            responsibility[start + k] = damping * responsibility[start + k] + (1 - damping) * fresh;
        }
    }

    // Each row joins its most similar exemplar, each cluster takes the member most similar to the others as its exemplar,
    // and the rows are assigned once more. Clusters are numbered by the row of their exemplar.
    private static int[] Refine(double[] similarity, int n, ref int[] exemplars)
    {
        var labels = Assign(similarity, n, exemplars);
        for (int k = 0; k < exemplars.Length; k++)
        {
            var members = Enumerable.Range(0, n).Where(i => labels[i] == k).ToArray();
            double best = double.NegativeInfinity;
            foreach (int candidate in members)
            {
                double total = members.Sum(member => similarity[member * n + candidate]);
                if (!(total > best)) continue;
                best = total;
                exemplars[k] = candidate;
            }
        }

        labels = Assign(similarity, n, exemplars);
        var rowOf = exemplars;
        var sorted = exemplars.OrderBy(row => row).ToArray();
        exemplars = sorted;
        return labels.Select(k => Array.BinarySearch(sorted, rowOf[k])).ToArray();
    }

    private static int[] Assign(double[] similarity, int n, int[] exemplars)
    {
        var assigned = new int[n];
        for (int i = 0; i < n; i++)
        {
            for (int k = 1; k < exemplars.Length; k++)
            {
                if (similarity[i * n + exemplars[k]] > similarity[i * n + exemplars[assigned[i]]]) assigned[i] = k;
            }
        }

        for (int k = 0; k < exemplars.Length; k++) assigned[exemplars[k]] = k;
        return assigned;
    }

    /// <summary>
    /// Labels each row by its most similar exemplar. With precomputed similarities, <paramref name="x"/> holds the
    /// similarity of each new row to every training row. Every label is -1 if training found no exemplars.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        if (_exemplarIndices is not { Length: > 0 } exemplars || ClusterCenters is null)
        {
            return ClusteringTensorOps.FromIntArray<T>(Enumerable.Repeat(-1, x.Rows).ToArray());
        }

        if (_standardizedExemplars is not null && ColumnsAreFeatures) return PredictByCenters(x, _featureMeans, _featureStds, _standardizedExemplars);

        int[] labels = ColumnsAreFeatures
            ? ClusteringTensorOps.NearestCenters(_options.DistanceMetric ?? new EuclideanDistance<T>(), x, ClusterCenters)
            : Engine.TensorArgMax(ClusteringTensorOps.SelectColumns(Tensor<T>.FromMatrix(x), exemplars), 1).ToArray();
        return ClusteringTensorOps.FromIntArray<T>(labels);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the exemplar points as a matrix.
    /// </summary>
    /// <param name="originalData">The original training data.</param>
    /// <returns>Matrix containing exemplar points.</returns>
    public Matrix<T> GetExemplars(Matrix<T> originalData)
    {
        ValidateIsTrained();

        if (_exemplarIndices is null || _exemplarIndices.Length == 0)
        {
            return new Matrix<T>(0, originalData.Columns);
        }

        return ClusteringTensorOps.SelectRows(originalData, _exemplarIndices);
    }
}
