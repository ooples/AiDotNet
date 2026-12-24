using AiDotNet.Helpers;
using System.Runtime.ExceptionServices;
using System.Threading;

namespace AiDotNet.TreeBoosting;

/// <summary>
/// The settings both histogram gradient boosting models share. A class each model fills in, not an interface on the
/// options: the options analyzer then sees every option being read.
/// </summary>
internal sealed class HistogramBoostingSettings
{
    public int? Seed { get; set; }

    public int MaxBins { get; set; }

    public int NumberOfIterations { get; set; }

    public double LearningRate { get; set; }

    public int? MaxDepth { get; set; }

    public int? MaxLeafNodes { get; set; }

    public int MinSamplesLeaf { get; set; }

    public double L1Regularization { get; set; }

    public double L2Regularization { get; set; }

    public double MaxFeatures { get; set; }

    public int[]? CategoricalFeatures { get; set; }

    public int[]? MonotonicConstraints { get; set; }

    public int[][]? InteractionConstraints { get; set; }

    public bool? UseEarlyStopping { get; set; }

    public double ValidationFraction { get; set; }

    public int EarlyStoppingRounds { get; set; }

    public double Tolerance { get; set; }

    public int NJobs { get; set; }
}

/// <summary>Trains histogram gradient boosting with scikit-learn's rules.</summary>
internal static class HistogramBooster
{
    // scikit-learn's early_stopping="auto".
    private const int AutomaticEarlyStoppingRows = 10_000;
    private const int RowsPerBlock = 8192;

    /// <param name="columns">The features, <c>columns[feature][row]</c>.</param>
    /// <param name="y">The targets, or class numbers.</param>
    /// <param name="weights">Row weights, or null.</param>
    /// <param name="objective">What to minimise.</param>
    /// <param name="settings">The model's options.</param>
    /// <param name="stratify">Keep the class shares of y in the rows held out for early stopping.</param>
    public static BoostedTreeModel Fit(double[][] columns, double[] y, double[]? weights, BoostingObjective objective,
        HistogramBoostingSettings settings, bool stratify)
    {
        Validate(settings, columns, y);
        bool[] isCategorical = CategoricalMask(settings.CategoricalFeatures, columns.Length);
        TreeGrowthSettings growth = GrowthSettings(settings, isCategorical);
        ParallelOptions parallel = Threads(settings.NJobs);
        Random random = settings.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(settings.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        bool earlyStopping = settings.UseEarlyStopping ?? y.Length > AutomaticEarlyStoppingRows;
        HeldOutRows? heldOut = null;
        if (earlyStopping && settings.ValidationFraction > 0)
        {
            (int[] train, int[] test) = Split(y, settings.ValidationFraction, stratify, random);
            heldOut = new HeldOutRows(Take(columns, test, parallel), Take(y, test), weights is null ? null : Take(weights, test));
            columns = Take(columns, train, parallel);
            y = Take(y, train);
            if (weights is not null) weights = Take(weights, train);
        }

        BinnedData data = BinnedData.Create(columns, weights, settings.MaxBins, isCategorical, random, parallel);
        double[]?[] categories = data.Features.Select(f => f.IsCategorical ? f.Edges : null).ToArray();
        double[] initial = objective.InitialScores(y, weights);
        double[][] raw = Filled(initial, y.Length);
        double[][] heldOutRaw = heldOut is null ? Array.Empty<double[]>() : Filled(initial, heldOut.Y.Length);

        // With weights every hessian is the row's weight, so only unweighted data can use the row counts instead.
        bool unitHessian = objective.HasUnitHessian && weights is null;
        double[][] gradients = Filled(new double[objective.Outputs], y.Length);
        double[][] hessians = unitHessian ? Filled(new double[objective.Outputs], 0) : Filled(new double[objective.Outputs], y.Length);
        var grower = new TreeGrower(data, growth, unitHessian, random, parallel);
        var trees = new List<BoostedTree[]>(settings.NumberOfIterations);
        var losses = new List<double>();
        if (earlyStopping) losses.Add(CurrentLoss());

        for (int iteration = 0; iteration < settings.NumberOfIterations; iteration++)
        {
            ForRows(y.Length, parallel, (from, to) => Derivatives(objective, y, weights, raw, gradients, hessians, unitHessian, from, to));

            var grown = new BoostedTree[objective.Outputs];
            for (int k = 0; k < grown.Length; k++)
            {
                double[] scores = raw[k];
                grower.Grow(gradients[k], hessians[k]);
                if (objective.RenewsLeaves)
                {
                    double learningRate = settings.LearningRate;
                    grower.ForEachLeaf((leaf, rows) =>
                    {
                        double value = RenewedLeaf(objective, y, weights, scores, leaf, rows);
                        leaf.Value = learningRate * Math.Max(leaf.Lower, Math.Min(leaf.Upper, value));
                    });
                }

                grown[k] = grower.ToTree();
                grower.ForEachLeaf((leaf, rows) =>
                {
                    for (int i = leaf.Start; i < leaf.Start + leaf.RowCount; i++) scores[rows[i]] += leaf.Value;
                });

                if (heldOut is not null)
                {
                    BoostedTree tree = grown[k];
                    double[] heldOutScores = heldOutRaw[k];
                    ForRows(heldOutScores.Length, parallel, (from, to) =>
                    {
                        for (int i = from; i < to; i++) heldOutScores[i] += tree.Predict(heldOut.Columns, categories, i);
                    });
                }
            }

            trees.Add(grown);
            if (!earlyStopping) continue;
            losses.Add(CurrentLoss());
            if (HasStalled(losses, settings.EarlyStoppingRounds, settings.Tolerance)) break;
        }

        return new BoostedTreeModel(columns.Length, initial, trees, categories, data.Spreads);

        double CurrentLoss() => heldOut is null
            ? objective.MeanLoss(y, weights, raw)
            : objective.MeanLoss(heldOut.Y, heldOut.Weights, heldOutRaw);
    }

    /// <summary>The thread limit for a NJobs setting: positive as is, negative counted back from the processors.</summary>
    public static ParallelOptions Threads(int jobs)
    {
        if (jobs == 0)
        {
            throw new InvalidOperationException("NJobs must be positive, or negative to count back from the processor count; got 0.");
        }

        return new ParallelOptions { MaxDegreeOfParallelism = jobs > 0 ? jobs : Math.Max(1, Environment.ProcessorCount + 1 + jobs) };
    }

    private static void Derivatives(BoostingObjective objective, double[] y, double[]? weights, double[][] raw,
        double[][] gradients, double[][] hessians, bool unitHessian, int from, int to)
    {
        objective.Derivatives(y, raw, gradients, hessians, from, to);
        if (weights is null) return;
        for (int k = 0; k < gradients.Length; k++)
        {
            for (int i = from; i < to; i++)
            {
                gradients[k][i] *= weights[i];
                if (!unitHessian) hessians[k][i] = objective.HasUnitHessian ? weights[i] : hessians[k][i] * weights[i];
            }
        }
    }

    private static double RenewedLeaf(BoostingObjective objective, double[] y, double[]? weights, double[] scores,
        TreeGrower.GrowingNode leaf, int[] rows)
    {
        var residuals = new double[leaf.RowCount];
        double[]? leafWeights = weights is null ? null : new double[leaf.RowCount];
        for (int i = 0; i < residuals.Length; i++)
        {
            int row = rows[leaf.Start + i];
            residuals[i] = y[row] - scores[row];
            if (leafWeights is not null && weights is not null) leafWeights[i] = weights[row];
        }

        return objective.RenewedLeaf(residuals, leafWeights);
    }

    /// <summary>True when none of the last losses beats the one before them by more than the tolerance.</summary>
    private static bool HasStalled(List<double> losses, int rounds, double tolerance)
    {
        if (losses.Count < rounds + 1) return false;
        double limit = losses[losses.Count - rounds - 1] - tolerance;
        for (int i = losses.Count - rounds; i < losses.Count; i++)
        {
            if (losses[i] < limit) return false;
        }

        return true;
    }

    /// <summary>
    /// Draws the held-out rows. Stratified, each class gives its share, but always keeps a row to train on;
    /// scikit-learn refuses a class with a single row instead.
    /// </summary>
    private static (int[] Train, int[] Test) Split(double[] y, double share, bool stratify, Random random)
    {
        int testRows = (int)Math.Ceiling(y.Length * share);
        if (testRows >= y.Length)
        {
            throw new ArgumentException(
                $"Early stopping holds out {testRows} of {y.Length} rows and leaves none to train on. " +
                "Lower ValidationFraction, set it to 0 to watch the training loss, or turn UseEarlyStopping off.");
        }

        int[] order = Enumerable.Range(0, y.Length).ToArray();
        for (int i = order.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        var isTest = new bool[y.Length];
        if (!stratify)
        {
            for (int i = 0; i < testRows; i++) isTest[order[i]] = true;
        }
        else
        {
            int[][] classes = order.GroupBy(row => y[row]).OrderBy(group => group.Key).Select(group => group.ToArray()).ToArray();
            double[] wanted = classes.Select(rows => (double)testRows * rows.Length / y.Length).ToArray();
            int[] taken = classes.Select((rows, c) => Math.Min(rows.Length - 1, (int)wanted[c])).ToArray();
            int left = testRows - taken.Sum();
            // The rounded-off rows go to the classes that lost most; a class without a spare row is passed over.
            while (left > 0)
            {
                int[] open = Enumerable.Range(0, classes.Length).Where(c => taken[c] < classes[c].Length - 1).ToArray();
                if (open.Length == 0) break;
                foreach (int c in open.OrderByDescending(c => wanted[c] - taken[c]).Take(left))
                {
                    taken[c]++;
                    left--;
                }
            }

            for (int c = 0; c < classes.Length; c++)
            {
                for (int i = 0; i < taken[c]; i++) isTest[classes[c][i]] = true;
            }
        }

        int[] test = Enumerable.Range(0, y.Length).Where(row => isTest[row]).ToArray();
        if (test.Length == 0)
        {
            throw new ArgumentException("Early stopping needs a class with at least two rows to hold one out.");
        }

        return (Enumerable.Range(0, y.Length).Where(row => !isTest[row]).ToArray(), test);
    }

    private static TreeGrowthSettings GrowthSettings(HistogramBoostingSettings settings, bool[] isCategorical)
    {
        int features = isCategorical.Length;
        int[]? monotonic = settings.MonotonicConstraints;
        if (monotonic is not null)
        {
            if (monotonic.Length != features || monotonic.Any(d => d < -1 || d > 1))
            {
                throw new ArgumentException(
                    $"MonotonicConstraints needs one entry of -1, 0 or 1 for each of the {features} features.");
            }

            int clash = Enumerable.Range(0, features).Where(f => isCategorical[f] && monotonic[f] != 0).DefaultIfEmpty(-1).First();
            if (clash >= 0) throw new ArgumentException($"Categorical feature {clash} cannot have a monotonic constraint.");
            if (monotonic.All(d => d == 0)) monotonic = null;
        }

        int[][]? groups = settings.InteractionConstraints;
        if (groups is not null)
        {
            if (groups.Any(group => group is null || group.Any(f => f < 0 || f >= features)))
            {
                throw new ArgumentException($"InteractionConstraints must hold feature indices from 0 to {features - 1}.");
            }

            // Features in no group form one of their own.
            int[] rest = Enumerable.Range(0, features).Except(groups.SelectMany(group => group)).ToArray();
            if (rest.Length > 0) groups = groups.Append(rest).ToArray();
        }

        return new TreeGrowthSettings
        {
            MaxLeafNodes = settings.MaxLeafNodes,
            MaxDepth = settings.MaxDepth,
            MinSamplesLeaf = settings.MinSamplesLeaf,
            L1 = settings.L1Regularization,
            L2 = settings.L2Regularization,
            FeatureShare = settings.MaxFeatures,
            LearningRate = settings.LearningRate,
            Monotonic = monotonic,
            InteractionGroups = groups,
        };
    }

    private static bool[] CategoricalMask(int[]? categorical, int features)
    {
        var mask = new bool[features];
        foreach (int f in categorical ?? Array.Empty<int>())
        {
            if (f < 0 || f >= features)
            {
                throw new ArgumentException($"CategoricalFeatures must hold feature indices from 0 to {features - 1}; got {f}.");
            }

            mask[f] = true;
        }

        return mask;
    }

    private static void Validate(HistogramBoostingSettings settings, double[][] columns, double[] y)
    {
        if (y.Length == 0 || columns.Length == 0) throw new ArgumentException("Training needs at least one row and one feature.");
        if (y.Any(value => double.IsNaN(value) || double.IsInfinity(value)))
        {
            throw new ArgumentException("The targets must not be NaN or infinite.");
        }

        // MaxBins stops one short of the 16-bit range to leave room for missing values.
        Require(settings.MaxBins is >= 2 and <= ushort.MaxValue, nameof(settings.MaxBins), $"from 2 to {ushort.MaxValue}", settings.MaxBins);
        Require(settings.NumberOfIterations >= 1, nameof(settings.NumberOfIterations), "at least 1", settings.NumberOfIterations);
        Require(settings.LearningRate > 0 && !double.IsInfinity(settings.LearningRate), nameof(settings.LearningRate), "above 0", settings.LearningRate);
        Require(settings.MaxDepth is null or >= 1, nameof(settings.MaxDepth), "null or at least 1", settings.MaxDepth);
        Require(settings.MaxLeafNodes is null or >= 2, nameof(settings.MaxLeafNodes), "null or at least 2", settings.MaxLeafNodes);
        Require(settings.MinSamplesLeaf >= 1, nameof(settings.MinSamplesLeaf), "at least 1", settings.MinSamplesLeaf);
        Require(settings.L1Regularization >= 0, nameof(settings.L1Regularization), "at least 0", settings.L1Regularization);
        Require(settings.L2Regularization >= 0, nameof(settings.L2Regularization), "at least 0", settings.L2Regularization);
        Require(settings.MaxFeatures is > 0 and <= 1, nameof(settings.MaxFeatures), "above 0 and at most 1", settings.MaxFeatures);
        Require(settings.ValidationFraction is >= 0 and < 1, nameof(settings.ValidationFraction), "from 0 to below 1", settings.ValidationFraction);
        Require(settings.EarlyStoppingRounds >= 1, nameof(settings.EarlyStoppingRounds), "at least 1", settings.EarlyStoppingRounds);
        Require(settings.Tolerance >= 0, nameof(settings.Tolerance), "at least 0", settings.Tolerance);
    }

    private static void Require(bool valid, string name, string range, object? value)
    {
        if (!valid) throw new ArgumentException($"{name} must be {range}; got {value ?? "null"}.");
    }

    private static void ForRows(int rows, ParallelOptions parallel, Action<int, int> body)
    {
        int blocks = (rows + RowsPerBlock - 1) / RowsPerBlock;
        WorkSharing.For(blocks, parallel, block => body(block * RowsPerBlock, Math.Min(rows, (block + 1) * RowsPerBlock)));
    }

    private static double[][] Filled(double[] values, int rows)
        => values.Select(value =>
        {
            var row = new double[rows];
            if (value != 0) for (int i = 0; i < rows; i++) row[i] = value;
            return row;
        }).ToArray();

    private static double[][] Take(double[][] columns, int[] rows, ParallelOptions parallel)
    {
        var taken = new double[columns.Length][];
        WorkSharing.For(columns.Length, parallel, f => taken[f] = Take(columns[f], rows));
        return taken;
    }

    private static double[] Take(double[] values, int[] rows)
    {
        var taken = new double[rows.Length];
        for (int i = 0; i < taken.Length; i++) taken[i] = values[rows[i]];
        return taken;
    }

    private sealed class HeldOutRows
    {
        public HeldOutRows(double[][] columns, double[] y, double[]? weights)
        {
            Columns = columns;
            Y = y;
            Weights = weights;
        }

        public double[][] Columns { get; }

        public double[] Y { get; }

        public double[]? Weights { get; }
    }
}

/// <summary>Runs numbered pieces of work on several threads.</summary>
/// <remarks>
/// Threads take one piece at a time, and the caller works too, so a thread the system has set aside holds up at most
/// the piece it is on. <see cref="System.Threading.Tasks.Parallel"/> hands out growing ranges, which leaves the others
/// waiting for a whole range when there are few, large pieces.
/// </remarks>
internal sealed class WorkSharing
{
    private readonly Action<int> _body;
    private readonly int _count;
    private readonly ManualResetEventSlim _finished = new(false);
    private int _next = -1;
    private int _done;
    private ExceptionDispatchInfo? _failure;

    private WorkSharing(int count, Action<int> body)
    {
        _count = count;
        _body = body;
    }

    /// <summary>
    /// The number of threads a limit allows; -1 stands for every processor. Always 1 on platforms without threads
    /// (WebAssembly), whatever the limit.
    /// </summary>
    public static int Threads(ParallelOptions limit)
        => ParallelProcessingHelper.RunsOnCallingThread ? 1
            : limit.MaxDegreeOfParallelism > 0 ? limit.MaxDegreeOfParallelism : Environment.ProcessorCount;

    /// <summary>Calls <paramref name="body"/> once for each number below <paramref name="count"/> and waits for all.</summary>
    /// <param name="count">The number of pieces.</param>
    /// <param name="limit">The thread limit.</param>
    /// <param name="body">Does one piece. Its first exception is rethrown here, after the other pieces have run.</param>
    public static void For(int count, ParallelOptions limit, Action<int> body)
    {
        int helpers = Math.Min(Threads(limit), count) - 1;
        if (helpers <= 0)
        {
            for (int i = 0; i < count; i++) body(i);
            return;
        }

        var work = new WorkSharing(count, body);
        for (int i = 0; i < helpers; i++) ThreadPool.UnsafeQueueUserWorkItem(state => (state as WorkSharing)?.Take(), work);
        work.Take();
        // A helper that starts late finds nothing left, so only pieces already begun are waited for.
        work._finished.Wait();
        work._failure?.Throw();
    }

    private void Take()
    {
        int piece;
        while ((piece = Interlocked.Increment(ref _next)) < _count)
        {
            try
            {
                _body(piece);
            }
            catch (Exception exception)
            {
                Interlocked.CompareExchange(ref _failure, ExceptionDispatchInfo.Capture(exception), null);
            }

            if (Interlocked.Increment(ref _done) == _count) _finished.Set();
        }
    }
}
