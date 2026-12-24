using AiDotNet.Enums;
using AiDotNet.Models.Options;
using Lane = System.Numerics.Vector<double>;

namespace AiDotNet.Classification.Linear;

/// <summary>How <see cref="SampleBySampleFit"/> chooses the size of a step.</summary>
internal enum SampleStep
{
    /// <summary>A learning rate times the gradient of the loss.</summary>
    Gradient,

    /// <summary>The step that puts the row exactly on the margin.</summary>
    PassiveAggressive,

    /// <summary>The same, but at most C.</summary>
    PassiveAggressiveCapped,

    /// <summary>The same, with 1 / (2 C) added to the divisor.</summary>
    PassiveAggressiveSoft,
}

/// <summary>What a fit needs from the options of the model.</summary>
internal sealed class SampleBySampleSettings
{
    internal SampleStep Step { get; set; } = SampleStep.Gradient;
    internal LinearLoss Loss { get; set; } = LinearLoss.Hinge;
    internal SGDLearningRateSchedule Schedule { get; set; } = SGDLearningRateSchedule.Constant;

    /// <summary>The first learning rate, or C for a passive-aggressive step.</summary>
    internal double Rate { get; set; } = 1.0;

    internal double PowerT { get; set; } = 0.5;
    /// <summary>The strength of the penalty. The optimal schedule uses it without a penalty as well.</summary>
    internal double Alpha { get; set; }

    internal bool Penalized { get; set; }

    /// <summary>The share of the penalty on absolute values; the rest is on squares.</summary>
    internal double L1Share { get; set; }

    internal bool FitIntercept { get; set; } = true;
    internal int MaxEpochs { get; set; } = 1000;
    internal double Tolerance { get; set; } = 1e-3;
    internal bool Shuffle { get; set; } = true;
    internal int Patience { get; set; } = 5;

    /// <summary>The share of the rows that is kept back to decide when to stop, or null to decide by the objective.</summary>
    internal double? ValidationFraction { get; set; }

    /// <summary>The number of steps after which the weights are averaged, or null for the last weights.</summary>
    internal int? AverageAfter { get; set; }

    internal Random? Random { get; set; }
}

/// <summary>
/// Trains linear machines one row at a time: stochastic gradient descent, the perceptron and the passive-aggressive models.
/// </summary>
/// <remarks>
/// The order of the updates, the learning rates and the stopping rule are those of scikit-learn's <c>SGDClassifier</c> (BSD
/// 3-Clause), so with the same row order the weights are the same. Two things differ on purpose. A passive-aggressive step counts
/// the intercept as a column of ones, as in Crammer et al. (2006), so the row lands exactly on the margin; scikit-learn leaves it
/// out of the squared length. And averaged weights are the plain mean of the weights after each step, also with an L1 penalty.
/// </remarks>
internal sealed class SampleBySampleFit
{
    private const double LargestGradient = 1e12;
    private const double SmallestAdaptiveRate = 1e-6;

    /// <summary>The weights, one machine after another.</summary>
    internal double[] Weights { get; private set; } = Array.Empty<double>();

    internal double[] Intercepts { get; private set; } = Array.Empty<double>();

    /// <summary>The largest number of passes over the rows that a machine took.</summary>
    internal int Epochs { get; private set; }

    internal SolverStopReason StopReason { get; private set; }

    /// <summary>The sum of the objectives of all machines after each pass.</summary>
    internal double[] History { get; private set; } = Array.Empty<double>();

    private sealed class Machine
    {
        internal double[] Weights = Array.Empty<double>();
        internal double Intercept;
        internal bool LimitReached;
        internal List<double> History = new();
    }

    /// <param name="values">The rows, one after another.</param>
    /// <param name="columns">The number of columns.</param>
    /// <param name="classOfRow">The class of every row.</param>
    /// <param name="classes">The number of classes. Two give one machine, more give one machine per class.</param>
    /// <param name="rowWeights">A weight per row, or null.</param>
    /// <param name="settings">The settings.</param>
    internal static SampleBySampleFit Fit(
        double[] values, int columns, int[] classOfRow, int classes, double[]? rowWeights, SampleBySampleSettings settings)
    {
        int count = classes == 2 ? 1 : classes, rows = classOfRow.Length;
        bool[]? held = settings.ValidationFraction is { } share && settings.Random is { } random
            ? HoldRowsBack(classOfRow, classes, share, random)
            : null;

        // Every machine has its own random numbers, so the result does not depend on how many run at a time.
        var seeds = new int[count];
        for (int m = 0; m < count && settings.Shuffle && settings.Random is not null; m++) seeds[m] = settings.Random.Next();

        var machines = new Machine[count];
        void Run(int m) => machines[m] = FitMachine(
            values, columns, classOfRow, classes == 2 ? 1 : m, rowWeights, held, settings,
            settings.Shuffle ? RandomHelper.CreateSeededRandom(seeds[m]) : null);
        if (count > 1 && (long)rows * columns >= 1 << 14)
        {
            try
            {
                Parallel.For(0, count, Run);
            }
            catch (AggregateException error)
            {
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(error.InnerExceptions[0]).Throw();
            }
        }
        else
        {
            for (int m = 0; m < count; m++) Run(m);
        }

        var weights = new double[count * columns];
        for (int m = 0; m < count; m++) Array.Copy(machines[m].Weights, 0, weights, m * columns, columns);
        int epochs = machines.Max(machine => machine.History.Count);
        return new SampleBySampleFit
        {
            Weights = weights,
            Intercepts = Array.ConvertAll(machines, machine => machine.Intercept),
            Epochs = epochs,
            StopReason = machines.Any(machine => machine.LimitReached) ? SolverStopReason.IterationLimit
                : held is null ? SolverStopReason.Converged : SolverStopReason.SolverSpecific,

            // A machine that has finished keeps its last objective.
            History = Enumerable.Range(0, epochs)
                .Select(e => machines.Sum(machine => machine.History[Math.Min(e, machine.History.Count - 1)])).ToArray(),
        };
    }

    // The same share of every class, at least one row of it, and at least one row stays for training.
    private static bool[] HoldRowsBack(int[] classOfRow, int classes, double share, Random random)
    {
        var held = new bool[classOfRow.Length];
        for (int c = 0; c < classes; c++)
        {
            int[] members = Enumerable.Range(0, classOfRow.Length).Where(row => classOfRow[row] == c).ToArray();
            if (members.Length < 2)
            {
                throw new ArgumentException("Early stopping needs at least two rows of every class: one to train on and one to check.");
            }

            Shuffle(members, random);
            int take = Math.Min(members.Length - 1, Math.Max(1, (int)Math.Round(share * members.Length)));
            for (int i = 0; i < take; i++) held[members[i]] = true;
        }

        return held;
    }

    private static void Shuffle(int[] items, Random random)
    {
        for (int i = items.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (items[i], items[j]) = (items[j], items[i]);
        }
    }

    private static Machine FitMachine(
        double[] values, int columns, int[] classOfRow, int positive, double[]? rowWeights, bool[]? held,
        SampleBySampleSettings settings, Random? random)
    {
        int[] order = Enumerable.Range(0, classOfRow.Length).Where(row => held is null || !held[row]).ToArray();
        var weights = new double[columns];
        double[]? average = settings.AverageAfter is null ? null : new double[columns];
        double[]? received = settings.Penalized && settings.L1Share > 0.0 && settings.Alpha > 0.0 ? new double[columns] : null;
        double alpha = settings.Alpha, penalty = settings.Penalized ? alpha : 0.0, l1Share = settings.L1Share;
        double intercept = 0.0, averageIntercept = 0.0, eta = settings.Rate, totalL1 = 0.0;
        double squares = 0.0, absolutes = 0.0, best = held is null ? double.PositiveInfinity : double.NegativeInfinity;
        long step = 1;
        int withoutImprovement = 0;

        // Bottou's heuristic: the first rate is what suits weights of a typical size.
        double optimalStart = settings.Schedule == SGDLearningRateSchedule.Optimal ? Math.Sqrt(Math.Sqrt(alpha)) / alpha : 0.0;
        var machine = new Machine { Weights = weights, LimitReached = true };
        for (int epoch = 0; epoch < settings.MaxEpochs; epoch++)
        {
            if (random is not null) Shuffle(order, random);
            double objective = 0.0;
            foreach (int row in order)
            {
                int at = row * columns;
                double target = classOfRow[row] == positive ? 1.0 : -1.0;
                double score = Dot(values, at, weights) + intercept;
                if (settings.Step == SampleStep.Gradient)
                {
                    if (settings.Schedule == SGDLearningRateSchedule.Optimal) eta = 1.0 / (alpha * (optimalStart + step - 1));
                    else if (settings.Schedule == SGDLearningRateSchedule.InverseScaling) eta = settings.Rate / Math.Pow(step, settings.PowerT);
                }

                var (loss, gradient) = LossAndGradient(settings.Loss, target, score);
                objective += loss + penalty * ((1.0 - l1Share) * 0.5 * squares + l1Share * absolutes);
                double change;
                if (settings.Step == SampleStep.Gradient)
                {
                    change = -eta * Math.Max(-LargestGradient, Math.Min(LargestGradient, gradient));
                }
                else
                {
                    double length = Dot(values, at, values, at, columns) + (settings.FitIntercept ? 1.0 : 0.0);
                    if (length == 0.0) continue;
                    change = target * settings.Step switch
                    {
                        SampleStep.PassiveAggressiveCapped => Math.Min(settings.Rate, loss / length),
                        SampleStep.PassiveAggressiveSoft => loss / (length + 0.5 / settings.Rate),
                        _ => loss / length,
                    };
                }

                if (rowWeights is not null) change *= rowWeights[row];

                // A shrink below zero would turn the weights around, so it stops at zero.
                double shrink = Math.Max(0.0, 1.0 - (1.0 - l1Share) * eta * penalty);
                if (shrink != 1.0 || change != 0.0) squares = ShrinkAndAdd(weights, shrink, values, at, change);
                if (settings.FitIntercept) intercept += change;
                if (average is not null && step >= settings.AverageAfter)
                {
                    double part = 1.0 / (step - settings.AverageAfter.Value + 1);
                    MoveTowards(average, weights, part);
                    averageIntercept += (intercept - averageIntercept) * part;
                }

                if (received is not null)
                {
                    totalL1 += l1Share * eta * penalty;
                    (squares, absolutes) = PullToZero(weights, received, totalL1);
                }

                step++;
            }

            if (!Finite(weights) || double.IsNaN(intercept) || double.IsInfinity(intercept))
            {
                throw new InvalidOperationException(
                    $"The weights overflowed in pass {epoch + 1}. Scale the features to a similar range, or lower the learning rate.");
            }

            objective /= order.Length;
            machine.History.Add(objective);
            bool improved;
            if (held is null)
            {
                improved = !(objective > best - settings.Tolerance);
                best = Math.Min(best, objective);
            }
            else
            {
                double accuracy = Accuracy(values, columns, classOfRow, positive, rowWeights, held, weights, intercept);
                improved = !(accuracy < best + settings.Tolerance);
                best = Math.Max(best, accuracy);
            }

            withoutImprovement = improved ? 0 : withoutImprovement + 1;
            if (withoutImprovement < settings.Patience) continue;
            if (settings.Schedule == SGDLearningRateSchedule.Adaptive && eta > SmallestAdaptiveRate)
            {
                eta /= 5.0;
                withoutImprovement = 0;
                continue;
            }

            machine.LimitReached = false;
            break;
        }

        bool averaged = average is not null && step > settings.AverageAfter;
        machine.Weights = averaged && average is not null ? average : weights;
        machine.Intercept = averaged ? averageIntercept : intercept;
        return machine;
    }

    /// <summary>The loss of one row, and its derivative by the score.</summary>
    internal static (double Loss, double Gradient) LossAndGradient(LinearLoss loss, double target, double score)
    {
        double margin = target * score;
        switch (loss)
        {
            case LinearLoss.Hinge:
                return margin <= 1.0 ? (1.0 - margin, -target) : (0.0, 0.0);
            case LinearLoss.Perceptron:
                return margin <= 0.0 ? (-margin, -target) : (0.0, 0.0);
            case LinearLoss.SquaredHinge:
                double gap = 1.0 - margin;
                return gap > 0.0 ? (gap * gap, -2.0 * target * gap) : (0.0, 0.0);
            case LinearLoss.Log:
                // Written so that neither side overflows.
                double small = Math.Exp(-Math.Abs(margin));
                double value = margin > 0.0 ? Math.Log(1.0 + small) : Math.Log(1.0 + small) - margin;
                return (value, -target * (margin > 0.0 ? small / (1.0 + small) : 1.0 / (1.0 + small)));
            case LinearLoss.ModifiedHuber:
                if (margin >= 1.0) return (0.0, 0.0);
                return margin >= -1.0
                    ? ((1.0 - margin) * (1.0 - margin), -2.0 * target * (1.0 - margin))
                    : (-4.0 * margin, -4.0 * target);
            default:
                throw new InvalidOperationException($"Unknown Loss {loss}.");
        }
    }

    private static double Accuracy(
        double[] values, int columns, int[] classOfRow, int positive, double[]? rowWeights, bool[] held, double[] weights, double intercept)
    {
        double right = 0.0, total = 0.0;
        for (int row = 0; row < held.Length; row++)
        {
            if (!held[row]) continue;
            double weight = rowWeights is null ? 1.0 : rowWeights[row];
            total += weight;
            if (Dot(values, row * columns, weights) + intercept > 0.0 == (classOfRow[row] == positive)) right += weight;
        }

        return total > 0.0 ? right / total : 0.0;
    }

    private static double Dot(double[] rows, int at, double[] weights) => Dot(rows, at, weights, 0, weights.Length);

    private static double Dot(double[] a, int atA, double[] b, int atB, int length)
    {
        int width = Lane.Count, j = 0;
        var sums = Lane.Zero;
        for (; j <= length - width; j += width) sums += new Lane(a, atA + j) * new Lane(b, atB + j);
        double sum = System.Numerics.Vector.Dot(sums, Lane.One);
        for (; j < length; j++) sum += a[atA + j] * b[atB + j];
        return sum;
    }

    // weights = shrink * weights + change * row; returns the sum of the squares of the new weights.
    private static double ShrinkAndAdd(double[] weights, double shrink, double[] rows, int at, double change)
    {
        int width = Lane.Count, j = 0;
        var factor = new Lane(shrink);
        var step = new Lane(change);
        var sums = Lane.Zero;
        for (; j <= weights.Length - width; j += width)
        {
            var updated = new Lane(weights, j) * factor + new Lane(rows, at + j) * step;
            updated.CopyTo(weights, j);
            sums += updated * updated;
        }

        double sum = System.Numerics.Vector.Dot(sums, Lane.One);
        for (; j < weights.Length; j++)
        {
            weights[j] = weights[j] * shrink + rows[at + j] * change;
            sum += weights[j] * weights[j];
        }

        return sum;
    }

    private static void MoveTowards(double[] average, double[] weights, double part)
    {
        int width = Lane.Count, j = 0;
        var share = new Lane(part);
        for (; j <= weights.Length - width; j += width)
        {
            var old = new Lane(average, j);
            (old + (new Lane(weights, j) - old) * share).CopyTo(average, j);
        }

        for (; j < weights.Length; j++) average[j] += (weights[j] - average[j]) * part;
    }

    // The cumulative L1 penalty of Tsuruoka, Tsujii and Ananiadou (2009): every weight has received up to now what it could take
    // without crossing zero. Returns the sums of the squares and of the absolute values of the weights.
    private static (double Squares, double Absolutes) PullToZero(double[] weights, double[] received, double total)
    {
        double squares = 0.0, absolutes = 0.0;
        for (int j = 0; j < weights.Length; j++)
        {
            double before = weights[j], after = before;
            if (before > 0.0) after = Math.Max(0.0, before - (total + received[j]));
            else if (before < 0.0) after = Math.Min(0.0, before + (total - received[j]));
            received[j] += after - before;
            weights[j] = after;
            squares += after * after;
            absolutes += Math.Abs(after);
        }

        return (squares, absolutes);
    }

    private static bool Finite(double[] values)
    {
        foreach (double value in values)
        {
            if (double.IsNaN(value) || double.IsInfinity(value)) return false;
        }

        return true;
    }
}
