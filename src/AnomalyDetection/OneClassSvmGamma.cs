using System.IO;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// Works out the gamma of a saved one-class SVM whose file does not contain it, from its support vectors.
/// </summary>
internal static class OneClassSvmGamma
{
    /// <summary>
    /// Finds the gamma for which the saved offset is the mean decision sum of the support vectors that are not at their bound.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The solver sets the offset rho to that mean, sum over j of alpha_j * exp(-gamma * |x_i - x_j|^2), which falls as gamma
    /// grows, so rho determines gamma. The old default, 1 / columns, is recognised first, because it gives rho exactly.
    /// </para>
    /// <para>
    /// The file does not say whether the largest multipliers are at the bound 1 / (nu * rows). They are taken to be if
    /// nu * rows comes out as a multiple of 0.01. Otherwise both readings are tried, and the file is refused if they
    /// lead to different values. It is also refused if gamma was so large, or so small, that rho hardly depends on it.
    /// </para>
    /// </remarks>
    /// <param name="supportVectors">The saved support vectors.</param>
    /// <param name="alphas">Their multipliers, which sum to 1.</param>
    /// <param name="rho">The saved offset.</param>
    /// <param name="gamma">The gamma the detector was created with, or null for the default.</param>
    /// <exception cref="InvalidDataException">The file does not determine gamma, or not the given one.</exception>
    internal static double Recover<T>(Matrix<T> supportVectors, Vector<T> alphas, T rho, double? gamma)
    {
        double automatic = 1.0 / supportVectors.Columns;
        double[] weights = alphas.AsTensor().Contiguous().Cast<double>().ToArray();
        int n = weights.Length;
        if (n == 0) throw Unknown();
        bool isDouble = typeof(T) == typeof(double);
        double target = Convert.ToDouble(rho);
        double exact = Math.Abs(target) * (isDouble ? 1e-12 : 3e-7);
        double largest = weights.Max();
        double solverTolerance = 1.001e-3 * largest + exact;
        int[] all = Enumerable.Range(0, n).ToArray();
        int[] below = all.Where(i => weights[i] < largest).ToArray();
        var rows = AnomalyTensorOps.ToTensor(supportVectors).Contiguous().Cast<double>();
        double[] distances = AnomalyTensorOps.PairwiseSquaredDistances(rows, rows).Contiguous().ToArray();

        // How far the decision sum of a support vector lies above rho, and how fast that falls with gamma
        (double Value, double Slope) Excess(int i, double value)
        {
            double sum = -target, slope = 0.0;
            for (int j = 0; j < n; j++)
            {
                double distance = distances[i * n + j];
                double term = weights[j] * Math.Exp(-value * distance);
                sum += term;
                slope += distance * term;
            }

            return (sum, slope);
        }

        bool Matches(int[] free, double value) => free.Length > 0 && Math.Abs(free.Average(i => Excess(i, value).Value)) <= exact;

        // The part of rho that similar, and not only equal, support vectors add
        double FromSimilar(int[] free) => free.Length == 0 ? 0.0 : target - free.Average(i =>
        {
            double equal = 0.0;
            for (int j = 0; j < n; j++) equal += distances[i * n + j] == 0.0 ? weights[j] : 0.0;
            return equal;
        });

        if (gamma is double own && (Matches(below, own) || Matches(all, own) ||
            below.Length == 0 && all.All(i => Excess(i, own).Value <= solverTolerance)))
        {
            return own;
        }

        foreach (int[] free in new[] { below, all })
        {
            if (FromSimilar(free) > 100.0 * exact && Matches(free, automatic)) return automatic;
        }

        double hundredths = 100.0 / largest;
        bool largestAtBound = Math.Abs(hundredths - Math.Round(hundredths)) <= hundredths * (isDouble ? 1e-9 : 1e-6);
        var found = new List<double>();
        foreach (int[] free in largestAtBound ? new[] { below } : new[] { below, all })
        {
            if (Math.Min(1.0 - target, FromSimilar(free)) < 1e4 * exact) throw Unknown();
            // The solver's tolerance is known only if the largest multipliers are at the bound
            if (Solve(free) is double value && (free == all || all.All(i =>
                {
                    double excess = Excess(i, value).Value;
                    return excess <= solverTolerance && (weights[i] == largest || excess >= -solverTolerance);
                })))
            {
                // Rounded to float, a multiplier just below the bound looks like one at the bound. One that could be free makes
                // the set of free ones uncertain.
                if (!isDouble && free == below && all.Any(i => weights[i] == largest && Excess(i, value).Value >= -solverTolerance))
                {
                    throw Unknown();
                }

                found.Add(value);
            }
        }

        if (found.Count == 0 || found.Max() / found.Min() - 1.0 > 1e-9) throw Unknown();
        return found[0];

        // The mean excess is convex and falls from 1 - rho, so Newton's method from the left never passes the root
        double? Solve(int[] free)
        {
            double value = automatic;
            for (int i = 0; i < 1000 && free.Average(k => Excess(k, value).Value) <= 0.0; i++) value /= 2.0;
            for (int i = 0; i < 1000; i++)
            {
                double excess = 0.0, slope = 0.0;
                foreach (int k in free)
                {
                    var (v, s) = Excess(k, value);
                    excess += v;
                    slope += s;
                }

                if (!(slope > 0.0)) return null;
                double next = value + excess / slope;
                if (!(next > value * (1.0 + 1e-14))) return value;
                value = next;
            }

            return null;
        }
    }

    private static InvalidDataException Unknown() => new(
        "This one-class SVM was saved by a version that did not store its gamma, and the file does not show which one it was " +
        "trained with. Create the detector with that gamma (1 / columns if none was given) and load the file again, or train it " +
        "again.");
}
