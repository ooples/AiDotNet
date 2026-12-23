namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// The Gaussian mixture of DAGMM (Zong et al., 2018, equations 5 and 6): its parameters follow in closed form from the rows and
/// their soft memberships, and the energy of a row is its negative log-likelihood.
/// </summary>
internal sealed class MixtureEnergy
{
    private readonly int _dimensions;
    private readonly double[] _shares;
    private readonly double[] _means;
    private readonly double[] _covariances;
    // Per component the inverse covariance, and log share - log(determinant of 2 pi covariance) / 2
    private readonly double[] _inverses;
    private readonly double[] _offsets;

    internal MixtureEnergy(double[] shares, double[] means, double[] covariances)
    {
        int components = shares.Length;
        _dimensions = means.Length / components;
        _shares = shares;
        _means = means;
        _covariances = covariances;
        _inverses = new double[covariances.Length];
        _offsets = new double[components];
        for (int k = 0; k < components; k++)
        {
            _offsets[k] = shares[k] > 0.0
                ? Math.Log(shares[k]) - 0.5 * (_dimensions * Math.Log(2.0 * Math.PI) + Invert(k))
                : double.NegativeInfinity;
        }
    }

    /// <summary>The share of every component.</summary>
    internal double[] Shares => _shares;

    /// <summary>The means, one component after the other.</summary>
    internal double[] Means => _means;

    /// <summary>The covariances, one component after the other.</summary>
    internal double[] Covariances => _covariances;

    /// <summary>The mixture of the given rows and memberships (one row after the other).</summary>
    internal static MixtureEnergy Fit(double[] rows, double[] memberships, int components, double regularization)
    {
        int count = memberships.Length / components;
        int d = rows.Length / count;
        var totals = new double[components];
        var means = new double[components * d];
        var covariances = new double[components * d * d];
        for (int i = 0; i < count; i++)
        {
            for (int k = 0; k < components; k++)
            {
                double membership = memberships[i * components + k];
                totals[k] += membership;
                for (int a = 0; a < d; a++) means[k * d + a] += membership * rows[i * d + a];
            }
        }

        for (int k = 0; k < components; k++)
        {
            for (int a = 0; a < d; a++) means[k * d + a] = totals[k] > 0.0 ? means[k * d + a] / totals[k] : 0.0;
        }

        for (int i = 0; i < count; i++)
        {
            for (int k = 0; k < components; k++)
            {
                if (!(totals[k] > 0.0)) continue;
                double membership = memberships[i * components + k] / totals[k];
                for (int a = 0; a < d; a++)
                {
                    double left = membership * (rows[i * d + a] - means[k * d + a]);
                    for (int b = 0; b < d; b++) covariances[(k * d + a) * d + b] += left * (rows[i * d + b] - means[k * d + b]);
                }
            }
        }

        var shares = new double[components];
        for (int k = 0; k < components; k++)
        {
            shares[k] = totals[k] / count;
            for (int a = 0; a < d; a++) covariances[(k * d + a) * d + a] += regularization;
        }

        return new MixtureEnergy(shares, means, covariances);
    }

    /// <summary>The energy of every row.</summary>
    internal double[] Energies(double[] rows)
    {
        var energies = new double[rows.Length / _dimensions];
        var logs = new double[_shares.Length];
        var difference = new double[_dimensions];
        var solved = new double[_dimensions];
        for (int i = 0; i < energies.Length; i++) energies[i] = -Logs(rows, i, logs, difference, solved);
        return energies;
    }

    /// <summary>
    /// The loss energyWeight * mean energy + covariancePenalty * sum of the inverse diagonal entries of all covariances, for
    /// the mixture fitted to these rows and memberships, with its gradients through the mixture's parameters.
    /// </summary>
    internal double Loss(double[] rows, double[] memberships, double regularization, double energyWeight,
        double covariancePenalty, double[] rowGradient, double[] membershipGradient)
    {
        int components = _shares.Length;
        int d = _dimensions;
        int count = rows.Length / d;
        double weight = energyWeight / count;
        double loss = 0.0;
        var logs = new double[components];
        var difference = new double[d];
        var solved = new double[d];
        var responsibilities = new double[components];
        // Per component the gradients of its mean and of its covariance
        var meanGradient = new double[components * d];
        var covarianceGradient = new double[components * d * d];
        for (int i = 0; i < count; i++)
        {
            double total = Logs(rows, i, logs, difference, solved);
            loss -= weight * total;
            for (int k = 0; k < components; k++)
            {
                if (!(_shares[k] > 0.0)) continue;
                double part = weight * Math.Exp(logs[k] - total);
                responsibilities[k] += part;
                Solve(rows, i, k, difference, solved);
                for (int a = 0; a < d; a++)
                {
                    rowGradient[i * d + a] += part * solved[a];
                    meanGradient[k * d + a] -= part * solved[a];
                    for (int b = 0; b < d; b++) covarianceGradient[(k * d + a) * d + b] -= 0.5 * part * solved[a] * solved[b];
                }
            }
        }

        var own = new double[components];
        for (int k = 0; k < components; k++)
        {
            if (!(_shares[k] > 0.0)) continue;
            for (int a = 0; a < d; a++)
            {
                int row = (k * d + a) * d;
                for (int b = 0; b < d; b++) covarianceGradient[row + b] += 0.5 * responsibilities[k] * _inverses[row + b];
                double variance = _covariances[row + a];
                loss += covariancePenalty / variance;
                covarianceGradient[row + a] -= covariancePenalty / (variance * variance);
            }

            for (int a = 0; a < d; a++)
            {
                int row = (k * d + a) * d;
                for (int b = 0; b < d; b++) own[k] += covarianceGradient[row + b] * (_covariances[row + b] - (a == b ? regularization : 0.0));
            }
        }

        // From the parameters to the rows and memberships. A covariance does not change with its mean, which is optimal.
        for (int i = 0; i < count; i++)
        {
            for (int k = 0; k < components; k++)
            {
                if (!(_shares[k] > 0.0)) continue;
                double size = _shares[k] * count;
                double membership = memberships[i * components + k];
                double change = -responsibilities[k] - own[k];
                for (int a = 0; a < d; a++) difference[a] = rows[i * d + a] - _means[k * d + a];
                for (int a = 0; a < d; a++)
                {
                    double product = 0.0;
                    for (int b = 0; b < d; b++) product += covarianceGradient[(k * d + a) * d + b] * difference[b];
                    change += difference[a] * (meanGradient[k * d + a] + product);
                    rowGradient[i * d + a] += membership / size * (meanGradient[k * d + a] + 2.0 * product);
                }

                membershipGradient[i * components + k] += change / size;
            }
        }

        return loss;
    }

    // Log share times density per component, and the logarithm of their sum
    private double Logs(double[] rows, int row, double[] logs, double[] difference, double[] solved)
    {
        double largest = double.NegativeInfinity;
        for (int k = 0; k < logs.Length; k++)
        {
            logs[k] = double.NegativeInfinity;
            if (!(_shares[k] > 0.0)) continue;
            Solve(rows, row, k, difference, solved);
            double distance = 0.0;
            for (int a = 0; a < _dimensions; a++) distance += difference[a] * solved[a];
            logs[k] = _offsets[k] - 0.5 * distance;
            largest = Math.Max(largest, logs[k]);
        }

        double sum = 0.0;
        for (int k = 0; k < logs.Length; k++) sum += Math.Exp(logs[k] - largest);
        return largest + Math.Log(sum);
    }

    // The row minus the mean, and the inverse covariance times that
    private void Solve(double[] rows, int row, int component, double[] difference, double[] solved)
    {
        int d = _dimensions;
        for (int a = 0; a < d; a++) difference[a] = rows[row * d + a] - _means[component * d + a];
        for (int a = 0; a < d; a++)
        {
            double sum = 0.0;
            for (int b = 0; b < d; b++) sum += _inverses[(component * d + a) * d + b] * difference[b];
            solved[a] = sum;
        }
    }

    // Fills in the inverse covariance through its Cholesky factor and returns the logarithm of the determinant
    private double Invert(int component)
    {
        int d = _dimensions;
        int start = component * d * d;
        var factor = new double[d * d];
        double logarithm = 0.0;
        for (int a = 0; a < d; a++)
        {
            for (int b = 0; b <= a; b++)
            {
                double value = _covariances[start + a * d + b];
                for (int c = 0; c < b; c++) value -= factor[a * d + c] * factor[b * d + c];
                if (a != b)
                {
                    factor[a * d + b] = value / factor[b * d + b];
                    continue;
                }

                if (!(value > 0.0) || double.IsInfinity(value))
                {
                    throw new InvalidOperationException("A covariance of the mixture is not positive definite. " +
                        "Lower the learning rate, or raise covarianceRegularization or covariancePenalty.");
                }

                factor[a * d + a] = Math.Sqrt(value);
                logarithm += Math.Log(value);
            }
        }

        var column = new double[d];
        for (int c = 0; c < d; c++)
        {
            for (int a = 0; a < d; a++)
            {
                double value = a == c ? 1.0 : 0.0;
                for (int b = 0; b < a; b++) value -= factor[a * d + b] * column[b];
                column[a] = value / factor[a * d + a];
            }

            for (int a = d - 1; a >= 0; a--)
            {
                for (int b = a + 1; b < d; b++) column[a] -= factor[b * d + a] * column[b];
                column[a] /= factor[a * d + a];
                _inverses[start + a * d + c] = column[a];
            }
        }

        return logarithm;
    }
}
