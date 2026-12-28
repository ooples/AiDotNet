using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Solvers.QuadraticProgramming;

namespace AiDotNet.Classification.SVM;

/// <summary>What <see cref="KernelClassifierFit.Fit"/> solves and how.</summary>
internal sealed class KernelClassifierSettings
{
    internal double C { get; set; } = 1.0;

    /// <summary>The nu of the nu formulation, or null for the C formulation.</summary>
    internal double? Nu { get; set; }

    internal double Tolerance { get; set; } = 1e-3;

    /// <summary>The most solver steps per machine, or a negative number for no limit.</summary>
    internal int MaxSteps { get; set; } = -1;

    internal bool Shrinking { get; set; } = true;

    internal double CacheMegabytes { get; set; } = 200.0;

    /// <summary>One machine per class against the rest instead of one per pair of classes.</summary>
    internal bool OneVsRest { get; set; }

    /// <summary>The folds of the probability calibration, or zero for none.</summary>
    internal int CalibrationFolds { get; set; }

    /// <summary>Deals the rows into the calibration folds.</summary>
    internal Random? Random { get; set; }

    /// <summary>
    /// Gets the number of every round, from zero, and the dual objective summed over the machines; returning false stops
    /// training. Null for none.
    /// </summary>
    internal Func<int, double, bool>? OnRound { get; set; }
}

/// <summary>A fitted kernel classifier: one or more two-class machines that share their support vectors.</summary>
internal sealed class KernelClassifierResult
{
    /// <summary>The rows with a multiplier above zero in any machine, ordered by class.</summary>
    internal int[] SupportRows { get; set; } = Array.Empty<int>();

    /// <summary>[machines, support vectors], row-major: the multiplier times the sign of the row in that machine.</summary>
    internal double[] Coefficients { get; set; } = Array.Empty<double>();

    internal double[] Intercepts { get; set; } = Array.Empty<double>();

    /// <summary>Per machine the A and B of the probability 1 / (1 + exp(A * decision + B)); null without calibration.</summary>
    internal double[]? Slopes { get; set; }

    internal double[]? Offsets { get; set; }

    internal int Steps { get; set; }

    internal SolverStopReason StopReason { get; set; } = SolverStopReason.Converged;

    /// <summary>Whether a nu machine ended with a margin that the tolerance does not tell from zero.</summary>
    internal bool NoMargin { get; set; }

    internal double[] History { get; set; } = Array.Empty<double>();
}

/// <summary>
/// Fits support vector classifiers in LIBSVM's formulation, for two or more classes, with a weight per row.
/// </summary>
/// <remarks>
/// <para>
/// Two classes give one machine whose decision is positive for the second class. More give one machine per pair of
/// classes (0,1), (0,2) ... (1,2) ..., positive for the first of the pair, or one per class against the rest, positive for
/// that class. The weight of a row multiplies its upper bound; a row of weight zero is left out.
/// </para>
/// <para>
/// A stop asked for by the caller ends the machine in progress. Each machine still to come then gets one round, so that
/// every class can be predicted.
/// </para>
/// </remarks>
internal static class KernelClassifierFit
{
    /// <summary>The most solver steps in one round.</summary>
    internal const int StepsPerRound = 1000;

    // Platt scaling. Bound Newton work and regularize both Hessian diagonals for nearly constant decisions.
    private const int SigmoidIterationLimit = 100;
    private const double SigmoidHessianRidge = 1e-12;
    // Stop when both partial derivatives are small, or when backtracking cannot find a useful step.
    private const double SigmoidGradientTolerance = 1e-9;
    private const double SigmoidMinimumStep = 1e-10;
    // Require an Armijo decrease, allowing for rounding in the sum of log losses.
    private const double SigmoidArmijoFactor = 1e-4;
    private const double SigmoidRelativeLossSlack = 1e-14;

    // Keep pair probabilities away from zero and one so coupling retains positive diagonal entries.
    private const double PairProbabilityFloor = 1e-7;
    // Wu–Lin–Weng coupling stops at this stationarity residual, with a cap for ill-conditioned pairs.
    private const int CouplingIterationLimit = 10000;
    private const double CouplingResidualTolerance = 1e-12;

    // The rows of a machine: the first Count of them on one side. Sign is that of the first side in the decision.
    private sealed class Machine
    {
        internal Machine(int[] first, int[] second, double sign)
        {
            Rows = first.Concat(second).ToArray();
            Count = first.Length;
            Sign = sign;
        }

        internal int[] Rows { get; }

        internal int Count { get; }

        internal double Sign { get; }
    }

    private sealed class MachineFit
    {
        internal MachineFit(double[] coefficients, double bias, KernelDualSolution solution, bool noMargin)
        {
            Coefficients = coefficients;
            Bias = bias;
            Solution = solution;
            NoMargin = noMargin;
        }

        internal double[] Coefficients { get; }

        internal double Bias { get; }

        internal KernelDualSolution Solution { get; }

        internal bool NoMargin { get; }
    }

    /// <summary>Fits the classifier.</summary>
    /// <param name="x">The training matrix, row-major. For a precomputed kernel, the kernel.</param>
    /// <param name="columns">Its number of columns.</param>
    /// <param name="classOfRow">The class index of every row.</param>
    /// <param name="classes">The number of classes, at least two, each with a row of positive weight.</param>
    /// <param name="weights">A weight of zero or more per row, or null when all are one.</param>
    /// <param name="kernel">The kernel.</param>
    /// <param name="settings">The formulation and the solver.</param>
    internal static KernelClassifierResult Fit(
        double[] x, int columns, int[] classOfRow, int classes, double[]? weights, KernelMap kernel, KernelClassifierSettings settings)
    {
        int n = classOfRow.Length;
        var machines = Machines(classOfRow, classes, weights, settings.OneVsRest);
        var fits = new MachineFit[machines.Count];
        bool watched = settings.OnRound is not null;
        var history = new List<double>();
        double finished = 0.0;
        bool stopped = false;
        if (watched || !kernel.AllowsThreads || machines.Count == 1)
        {
            for (int k = 0; k < machines.Count; k++)
            {
                BuildCancellation.ThrowIfRequested();
                int round = Math.Max(0, history.Count - 1);
                double before = finished;
                fits[k] = FitMachine(
                    x, columns, machines[k], weights, kernel, settings, settings.CacheMegabytes, stopped,
                    stopped ? null : (r, objective) =>
                    {
                        if (settings.OnRound is not { } report || report(round + r, before + objective)) return true;
                        stopped = true;
                        return false;
                    });
                finished = Append(history, finished, fits[k].Solution);
            }
        }
        else
        {
            double share = settings.CacheMegabytes / Math.Min(machines.Count, Environment.ProcessorCount);
            Parallel.For(0, machines.Count, new ParallelOptions { CancellationToken = BuildCancellation.Token }, k =>
            {
                BuildCancellation.ThrowIfRequested();
                fits[k] = FitMachine(
                    x, columns, machines[k], weights, kernel, settings, share, false, null);
            });
            foreach (var fit in fits) finished = Append(history, finished, fit.Solution);
        }

        // Rows by class, as LIBSVM lists its support vectors.
        var used = new bool[n];
        for (int k = 0; k < machines.Count; k++)
        {
            for (int i = 0; i < machines[k].Rows.Length; i++) used[machines[k].Rows[i]] |= fits[k].Coefficients[i] != 0.0;
        }

        int[] support = Enumerable.Range(0, n).Where(row => used[row]).OrderBy(row => classOfRow[row]).ToArray();
        var place = new int[n];
        for (int s = 0; s < support.Length; s++) place[support[s]] = s;
        var coefficients = new double[machines.Count * support.Length];
        for (int k = 0; k < machines.Count; k++)
        {
            for (int i = 0; i < machines[k].Rows.Length; i++)
            {
                double value = fits[k].Coefficients[i];
                if (value != 0.0) coefficients[k * support.Length + place[machines[k].Rows[i]]] = value;
            }
        }

        var result = new KernelClassifierResult
        {
            SupportRows = support,
            Coefficients = coefficients,
            Intercepts = fits.Select(fit => fit.Bias).ToArray(),
            Steps = (int)Math.Min(int.MaxValue, fits.Sum(fit => (long)fit.Solution.Steps)),
            StopReason = stopped && (settings.CalibrationFolds > 0 || fits.Any(fit => fit.Solution.StopReason != SolverStopReason.Converged))
                    ? SolverStopReason.StoppedByCallback
                : fits.Any(fit => fit.Solution.StopReason == SolverStopReason.IterationLimit) ? SolverStopReason.IterationLimit
                : fits.Any(fit => fit.Solution.StopReason == SolverStopReason.NoProgress) ? SolverStopReason.NoProgress
                : SolverStopReason.Converged,
            NoMargin = fits.Any(fit => fit.NoMargin),
            History = history.ToArray(),
        };
        if (settings.CalibrationFolds > 0 && !stopped)
            Calibrate(result, x, columns, machines, weights, kernel, settings);
        return result;
    }

    // The history is the objective summed over the machines so far, so each machine continues where the last one ended.
    private static double Append(List<double> history, double before, KernelDualSolution solution)
    {
        for (int h = history.Count == 0 ? 0 : 1; h < solution.History.Length; h++) history.Add(before + solution.History[h]);
        return before + solution.History[solution.History.Length - 1];
    }

    private static List<Machine> Machines(int[] classOfRow, int classes, double[]? weights, bool oneVsRest)
    {
        int[] all = Enumerable.Range(0, classOfRow.Length).Where(row => weights is null || weights[row] > 0.0).ToArray();
        int[][] byClass = Enumerable.Range(0, classes).Select(c => all.Where(row => classOfRow[row] == c).ToArray()).ToArray();
        if (classes == 2) return new List<Machine> { new(byClass[0], byClass[1], -1.0) };
        var machines = new List<Machine>();
        for (int c = 0; c < classes; c++)
        {
            if (oneVsRest)
            {
                machines.Add(new Machine(all.Where(row => classOfRow[row] != c).ToArray(), byClass[c], -1.0));
                continue;
            }

            for (int other = c + 1; other < classes; other++) machines.Add(new Machine(byClass[c], byClass[other], 1.0));
        }

        return machines;
    }

    private static MachineFit FitMachine(
        double[] x, int columns, Machine machine, double[]? weights, KernelMap kernel, KernelClassifierSettings settings,
        double cacheMegabytes, bool oneRound, Func<int, double, bool>? onRound, bool calibrationFold = false)
    {
        int size = machine.Rows.Length;
        var signs = new double[size];
        var upper = new double[size];
        for (int i = 0; i < size; i++)
        {
            signs[i] = i < machine.Count ? 1.0 : -1.0;
            upper[i] = (weights is null ? 1.0 : weights[machine.Rows[i]]) * (settings.Nu is null ? settings.C : 1.0);
        }

        var problem = new KernelDualProblem { Signs = signs, Upper = upper, Linear = new double[size] };
        if (settings.Nu is { } nu)
        {
            // Nu uses relative weights. Set their mean to one so the absolute stopping tolerance
            // sees the same problem at every weight scale. Only positive rows enter each machine.
            if (weights is not null)
            {
                double largest = upper.Max();
                double total = 0.0;
                for (int i = 0; i < size; i++)
                {
                    upper[i] /= largest; // Summing the original finite weights could overflow.
                    total += upper[i];
                }

                double scaleToRows = size / total;
                for (int i = 0; i < size; i++) upper[i] *= scaleToRows;
            }

            problem.SumPerSign = true;
            problem.Start = NuStart(upper, machine.Count, nu, calibrationFold);
        }
        else
        {
            problem.Linear = Enumerable.Repeat(-1.0, size).ToArray();
        }

        int limit = settings.MaxSteps;
        if (oneRound) limit = limit < 0 ? StepsPerRound : Math.Min(limit, StepsPerRound);
        var solution = new KernelDualSolver(x, columns, machine.Rows, kernel, cacheMegabytes)
            .Solve(problem, settings.Tolerance, limit, settings.Shrinking, onRound);
        double bias = solution.Bias[0], scale = machine.Sign;
        bool noMargin = false;
        if (settings.Nu is not null)
        {
            // The two constants give the position of the margin and its half width, which scales the decision to one there.
            double half = (solution.Bias[1] - solution.Bias[0]) / 2.0;
            bias = (solution.Bias[0] + solution.Bias[1]) / 2.0;
            scale = half > 0.0 ? scale / half : 0.0;
            noMargin = half <= settings.Tolerance;
        }

        var coefficients = new double[size];
        for (int i = 0; i < size; i++) coefficients[i] = scale * signs[i] * solution.Alphas[i];
        return new MachineFit(coefficients, scale * bias, solution, noMargin);
    }

    /// <summary>The largest nu that has a solution: the multipliers of each side must add up to half of nu's share.</summary>
    internal static double LargestNu(double first, double second) => 2.0 * Math.Min(first, second) / (first + second);

    // Fills the rows of each side in order until it holds half of nu times the total weight.
    private static double[] NuStart(double[] upper, int count, double nu, bool calibrationFold)
    {
        double first = upper.Take(count).Sum(), second = upper.Skip(count).Sum(), largest = LargestNu(first, second);
        // A held-out fold may change the class balance. Cap its nu at the feasible value below,
        // using these same normalized bounds. The main fit must reject infeasible requests.
        if (!calibrationFold && nu > largest * (1.0 + 1e-12))
        {
            throw new ArgumentException(
                $"Nu = {nu} is too large for two classes with total weights {first} and {second}; it must be at most {largest}.");
        }

        var start = new double[upper.Length];
        double left = Math.Min(nu, largest) * (first + second) / 2.0, right = left;
        for (int i = 0; i < start.Length; i++)
        {
            // The entire requested mass may be tiny. Clamp only negative
            // roundoff after snapping the previous multiplier to its upper bound.
            double room = Math.Max(0.0, i < count ? left : right);
            start[i] = Math.Abs(room - upper[i]) < 1e-12 * upper[i] ? upper[i] : Math.Min(upper[i], room);
            if (i < count) left -= start[i];
            else right -= start[i];
        }

        return start;
    }

    /// <summary>The decision of every machine for every row of the input: [rows, machines], row-major.</summary>
    /// <param name="input">The rows, row-major. For a precomputed kernel, their kernel with the training rows.</param>
    /// <param name="rows">Their number.</param>
    /// <param name="columns">The number of columns.</param>
    /// <param name="support">The support vectors.</param>
    /// <param name="kernel">The kernel.</param>
    /// <param name="coefficients">[machines, support vectors].</param>
    /// <param name="intercepts">One per machine.</param>
    internal static double[] Decide(
        double[] input, int rows, int columns, KernelPoints support, KernelMap kernel, double[] coefficients, double[] intercepts)
    {
        int machines = intercepts.Length, size = support.Count;
        var decisions = new double[rows * machines];
        void DecideRows(int start, int end)
        {
            var row = new double[size];
            for (int i = start; i < end; i++)
            {
                kernel.Row(input, i, support, row, parallel: false);
                for (int k = 0; k < machines; k++)
                {
                    double sum = intercepts[k];
                    int at = k * size;
                    for (int s = 0; s < size; s++) sum += coefficients[at + s] * row[s];
                    decisions[i * machines + k] = sum;
                }
            }
        }

        long work = (long)rows * size * (columns + machines + 8);
        if (!kernel.AllowsThreads || work < 1 << 20)
        {
            DecideRows(0, rows);
            return decisions;
        }

        int blocks = (int)Math.Min(rows, Math.Min(256, work >> 18));
        Parallel.For(0, blocks, b => DecideRows((int)((long)rows * b / blocks), (int)((long)rows * (b + 1) / blocks)));
        return decisions;
    }

    /// <summary>
    /// Turns the decisions of the pairwise machines into one score per class, as scikit-learn does: the votes, plus a
    /// share below one half for the summed decisions, which orders classes with equal votes.
    /// </summary>
    internal static double[] PairwiseScores(double[] decisions, int rows, int classes)
    {
        int machines = classes * (classes - 1) / 2;
        var scores = new double[rows * classes];
        var confidence = new double[classes];
        for (int i = 0; i < rows; i++)
        {
            Array.Clear(confidence, 0, classes);
            int at = i * machines, to = i * classes;
            for (int first = 0; first < classes; first++)
            {
                for (int second = first + 1; second < classes; second++, at++)
                {
                    confidence[first] += decisions[at];
                    confidence[second] -= decisions[at];
                    scores[to + (decisions[at] < 0.0 ? second : first)] += 1.0;
                }
            }

            for (int c = 0; c < classes; c++) scores[to + c] += confidence[c] / (3.0 * (Math.Abs(confidence[c]) + 1.0));
        }

        return scores;
    }

    /// <summary>The class with the most votes per row; the first of them when several have as many.</summary>
    internal static int[] PairwiseVotes(double[] decisions, int rows, int classes)
    {
        int machines = classes * (classes - 1) / 2;
        var winners = new int[rows];
        var votes = new int[classes];
        for (int i = 0; i < rows; i++)
        {
            Array.Clear(votes, 0, classes);
            int at = i * machines;
            for (int first = 0; first < classes; first++)
            {
                for (int second = first + 1; second < classes; second++, at++) votes[decisions[at] > 0.0 ? first : second]++;
            }

            winners[i] = Array.IndexOf(votes, votes.Max());
        }

        return winners;
    }

    // Fits a sigmoid per machine to decisions of rows its fit has not seen, by cross-validation (Platt).
    private static void Calibrate(
        KernelClassifierResult result, double[] x, int columns, List<Machine> machines, double[]? weights, KernelMap kernel,
        KernelClassifierSettings settings)
    {
        var random = settings.Random ?? throw new ArgumentException("Calibration needs a random generator.", nameof(settings));
        int folds = settings.CalibrationFolds;
        var decisions = machines.Select(machine => new double[machine.Rows.Length]).ToArray();
        var jobs = new List<(int Machine, bool[] Held)>();
        for (int k = 0; k < machines.Count; k++)
        {
            // LIBSVM shuffles both sides together; keeping their proportions in every fold gives other probabilities.
            int size = machines[k].Rows.Length;
            int[] order = Enumerable.Range(0, size).ToArray();
            Shuffle(order, random);
            for (int f = 0; f < folds; f++)
            {
                var held = new bool[size];
                for (int i = f; i < size; i += folds) held[order[i]] = true;
                jobs.Add((k, held));
            }
        }

        // Watched folds run serially so no other fold can start after a veto.
        // The ordinary fit history still describes only the decision machines.
        int round = Math.Max(0, result.History.Length - 1);
        bool stopped = false;
        bool Report(int _, double objective)
        {
            if (settings.OnRound is not { } callback || callback(round++, objective)) return true;
            stopped = true;
            return false;
        }

        void Run(int job)
        {
            var (k, held) = jobs[job];
            int[] rows = machines[k].Rows;
            int count = machines[k].Count;
            int[] kept = Enumerable.Range(0, rows.Length).Where(i => !held[i]).ToArray();
            int[] first = kept.Where(i => i < count).Select(i => rows[i]).ToArray();
            int[] second = kept.Where(i => i >= count).Select(i => rows[i]).ToArray();
            int[] left = Enumerable.Range(0, rows.Length).Where(i => held[i]).ToArray();
            double sign = machines[k].Sign;
            if (first.Length == 0 || second.Length == 0)
            {
                foreach (int i in left) decisions[k][i] = first.Length > 0 ? sign : second.Length > 0 ? -sign : 0.0;
                return;
            }

            var part = new Machine(first, second, sign);
            var fit = FitMachine(
                x, columns, part, weights, kernel, settings, settings.CacheMegabytes / Environment.ProcessorCount,
                false, settings.OnRound is null ? null : Report, calibrationFold: true);
            if (stopped) return;
            double[] coefficients = fit.Coefficients;
            int[] active = Enumerable.Range(0, coefficients.Length).Where(i => coefficients[i] != 0.0).ToArray();
            var support = kernel.Points(x, columns, Array.ConvertAll(active, i => part.Rows[i]));
            var row = new double[active.Length];
            foreach (int i in left)
            {
                kernel.Row(x, rows[i], support, row, parallel: false);
                double sum = fit.Bias;
                for (int s = 0; s < active.Length; s++) sum += coefficients[active[s]] * row[s];
                decisions[k][i] = sum;
            }
        }

        if (kernel.AllowsThreads && settings.OnRound is null) Parallel.For(0, jobs.Count, Run);
        else for (int job = 0; job < jobs.Count && !stopped; job++) Run(job);
        if (stopped)
        {
            result.StopReason = SolverStopReason.StoppedByCallback;
            return;
        }

        result.Slopes = new double[machines.Count];
        result.Offsets = new double[machines.Count];
        for (int k = 0; k < machines.Count; k++)
        {
            bool firstIsPositive = machines[k].Sign > 0.0;
            int count = machines[k].Count;
            (result.Slopes[k], result.Offsets[k]) = FitSigmoid(
                decisions[k], Enumerable.Range(0, decisions[k].Length).Select(i => i < count == firstIsPositive).ToArray());
        }
    }

    private static void Shuffle(int[] values, Random random)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int other = random.Next(i + 1);
            (values[i], values[other]) = (values[other], values[i]);
        }
    }

    /// <summary>
    /// Fits A and B of 1 / (1 + exp(A * decision + B)) by maximum likelihood with Platt's softened targets, using the
    /// Newton method of Lin, Lin and Weng (2007).
    /// </summary>
    internal static (double Slope, double Offset) FitSigmoid(double[] decisions, bool[] positive)
    {
        int positives = positive.Count(p => p), negatives = positive.Length - positives;
        double high = (positives + 1.0) / (positives + 2.0), low = 1.0 / (negatives + 2.0);
        double a = 0.0, b = Math.Log((negatives + 1.0) / (positives + 1.0));

        double Loss(double slope, double offset)
        {
            double sum = 0.0;
            for (int i = 0; i < decisions.Length; i++)
            {
                double z = decisions[i] * slope + offset, target = positive[i] ? high : low;
                sum += z >= 0.0 ? target * z + Math.Log(1.0 + Math.Exp(-z)) : (target - 1.0) * z + Math.Log(1.0 + Math.Exp(z));
            }

            return sum;
        }

        double loss = Loss(a, b);
        for (int iteration = 0; iteration < SigmoidIterationLimit; iteration++)
        {
            double haa = SigmoidHessianRidge, hbb = SigmoidHessianRidge, hab = 0.0, ga = 0.0, gb = 0.0;
            for (int i = 0; i < decisions.Length; i++)
            {
                double p = Sigmoid(decisions[i], a, b), curvature = p * (1.0 - p);
                double residual = (positive[i] ? high : low) - p;
                haa += decisions[i] * decisions[i] * curvature;
                hab += decisions[i] * curvature;
                hbb += curvature;
                ga += decisions[i] * residual;
                gb += residual;
            }

            if (Math.Abs(ga) < SigmoidGradientTolerance && Math.Abs(gb) < SigmoidGradientTolerance) break;
            double determinant = haa * hbb - hab * hab;
            double da = -(hbb * ga - hab * gb) / determinant, db = -(haa * gb - hab * ga) / determinant;
            double slope = ga * da + gb * db, length = 1.0;
            bool accepted = false;
            for (; length >= SigmoidMinimumStep; length /= 2.0)
            {
                double candidate = Loss(a + length * da, b + length * db);
                if (!(candidate < loss + SigmoidArmijoFactor * length * slope + SigmoidRelativeLossSlack * Math.Abs(loss))) continue;
                a += length * da;
                b += length * db;
                loss = candidate;
                accepted = true;
                break;
            }

            if (!accepted) break;
        }

        return (a, b);
    }

    private static double Sigmoid(double decision, double slope, double offset)
    {
        double z = decision * slope + offset;
        return z >= 0.0 ? Math.Exp(-z) / (1.0 + Math.Exp(-z)) : 1.0 / (1.0 + Math.Exp(z));
    }

    /// <summary>
    /// The class probabilities [rows, classes] from the decisions of the machines and their sigmoids.
    /// </summary>
    internal static double[] Probabilities(
        double[] decisions, int rows, int classes, bool oneVsRest, double[] slopes, double[] offsets)
    {
        int machines = slopes.Length;
        var probabilities = new double[rows * classes];
        var pairs = new double[classes * classes];
        var own = new double[classes];
        for (int i = 0; i < rows; i++)
        {
            double Pair(int k) => Math.Min(
                Math.Max(Sigmoid(decisions[i * machines + k], slopes[k], offsets[k]), PairProbabilityFloor),
                1.0 - PairProbabilityFloor);
            int at = i * classes;
            if (classes == 2)
            {
                probabilities[at + 1] = Pair(0);
                probabilities[at] = 1.0 - probabilities[at + 1];
                continue;
            }

            if (oneVsRest)
            {
                for (int c = 0; c < classes; c++) own[c] = Pair(c);
            }
            else
            {
                for (int first = 0, k = 0; first < classes; first++)
                {
                    for (int second = first + 1; second < classes; second++, k++)
                    {
                        pairs[first * classes + second] = Pair(k);
                        pairs[second * classes + first] = 1.0 - pairs[first * classes + second];
                    }
                }

                Couple(pairs, own);
            }

            double total = own.Sum();
            for (int c = 0; c < classes; c++) probabilities[at + c] = own[c] / total;
        }

        return probabilities;
    }

    // The probabilities that fit the pairwise ones best: the second method of Wu, Lin and Weng (2004).
    private static void Couple(double[] pairs, double[] p)
    {
        int k = p.Length;
        var q = new double[k * k];
        var product = new double[k];
        for (int t = 0; t < k; t++)
        {
            p[t] = 1.0 / k;
            for (int j = 0; j < k; j++)
            {
                if (j == t) continue;
                q[t * k + t] += pairs[j * k + t] * pairs[j * k + t];
                q[t * k + j] = -pairs[j * k + t] * pairs[t * k + j];
            }
        }

        for (int iteration = 0; iteration < CouplingIterationLimit; iteration++)
        {
            double value = 0.0, worst = 0.0;
            for (int t = 0; t < k; t++)
            {
                product[t] = 0.0;
                for (int j = 0; j < k; j++) product[t] += q[t * k + j] * p[j];
                value += p[t] * product[t];
            }

            for (int t = 0; t < k; t++) worst = Math.Max(worst, Math.Abs(product[t] - value));
            if (worst < CouplingResidualTolerance) return;
            for (int t = 0; t < k; t++)
            {
                double change = (value - product[t]) / q[t * k + t];
                p[t] += change;
                value = (value + change * (change * q[t * k + t] + 2.0 * product[t])) / (1.0 + change) / (1.0 + change);
                for (int j = 0; j < k; j++)
                {
                    product[j] = (product[j] + change * q[t * k + j]) / (1.0 + change);
                    p[j] /= 1.0 + change;
                }
            }
        }
    }
}
