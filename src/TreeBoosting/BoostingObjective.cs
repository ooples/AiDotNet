namespace AiDotNet.TreeBoosting;

/// <summary>
/// What boosting minimises: starting scores, gradients and hessians of the raw scores, and the loss that early stopping
/// watches. Raw scores and derivatives are <c>[output][row]</c>.
/// </summary>
internal abstract class BoostingObjective
{
    /// <summary>Trees per iteration.</summary>
    public virtual int Outputs => 1;

    /// <summary>True when every row's hessian is 1 before weighting, so histograms need only the row counts.</summary>
    public virtual bool HasUnitHessian => false;

    /// <summary>True when leaf values come from the residuals rather than from gradients and hessians.</summary>
    public virtual bool RenewsLeaves => false;

    public abstract double[] InitialScores(double[] y, double[]? weights);

    /// <summary>Writes the unweighted derivatives of rows <paramref name="from"/> to <paramref name="to"/>.</summary>
    public abstract void Derivatives(double[] y, double[][] raw, double[][] gradients, double[][] hessians, int from, int to);

    /// <summary>One row's loss, without terms the scores do not change.</summary>
    protected abstract double Loss(double y, double[][] raw, int row);

    /// <summary>The value of a leaf holding these residuals; both arrays may be reordered.</summary>
    public virtual double RenewedLeaf(double[] residuals, double[]? weights)
        => throw new InvalidOperationException($"{GetType().Name} does not renew leaf values.");

    public double MeanLoss(double[] y, double[]? weights, double[][] raw)
    {
        double sum = 0;
        double total = 0;
        for (int i = 0; i < y.Length; i++)
        {
            double weight = weights is null ? 1 : weights[i];
            sum += weight * Loss(y[i], raw, i);
            total += weight;
        }

        return sum / total;
    }

    protected static double Mean(double[] y, double[]? weights)
    {
        double sum = 0;
        double total = 0;
        for (int i = 0; i < y.Length; i++)
        {
            double weight = weights is null ? 1 : weights[i];
            sum += weight * y[i];
            total += weight;
        }

        return sum / total;
    }
}

internal sealed class SquaredErrorObjective : BoostingObjective
{
    public override bool HasUnitHessian => true;

    public override double[] InitialScores(double[] y, double[]? weights) => new[] { Mean(y, weights) };

    public override void Derivatives(double[] y, double[][] raw, double[][] gradients, double[][] hessians, int from, int to)
    {
        double[] score = raw[0];
        double[] gradient = gradients[0];
        for (int i = from; i < to; i++) gradient[i] = score[i] - y[i];
    }

    protected override double Loss(double y, double[][] raw, int row)
    {
        double difference = raw[0][row] - y;
        return 0.5 * difference * difference;
    }
}

/// <summary>The quantile loss; absolute error is the median, with the gradient doubled as in scikit-learn.</summary>
internal sealed class QuantileObjective : BoostingObjective
{
    private readonly double _level;
    private readonly double _above;
    private readonly double _below;

    private QuantileObjective(double level, double scale)
    {
        _level = level;
        _below = -level * scale;
        _above = (1 - level) * scale;
    }

    public static QuantileObjective AbsoluteError() => new(0.5, 2);

    public static QuantileObjective ForLevel(double level) => new(level, 1);

    public override bool HasUnitHessian => true;

    public override bool RenewsLeaves => true;

    public override double[] InitialScores(double[] y, double[]? weights)
        => new[] { WeightedOrder.Quantile((double[])y.Clone(), (double[]?)weights?.Clone(), _level) };

    // A row predicted exactly has gradient -level (-1 for absolute error), as in scikit-learn.
    public override void Derivatives(double[] y, double[][] raw, double[][] gradients, double[][] hessians, int from, int to)
    {
        double[] score = raw[0];
        double[] gradient = gradients[0];
        for (int i = from; i < to; i++) gradient[i] = score[i] > y[i] ? _above : _below;
    }

    protected override double Loss(double y, double[][] raw, int row)
    {
        double difference = raw[0][row] - y;
        return difference > 0 ? _above * difference : _below * difference;
    }

    public override double RenewedLeaf(double[] residuals, double[]? weights)
        => WeightedOrder.Quantile(residuals, weights, _level);
}

/// <summary>Half the Poisson deviance; the prediction is exp(raw score).</summary>
internal sealed class PoissonObjective : BoostingObjective
{
    public override double[] InitialScores(double[] y, double[]? weights)
        => new[] { Math.Log(Math.Max(Mean(y, weights), 10 * WeightedOrder.Epsilon)) };

    public override void Derivatives(double[] y, double[][] raw, double[][] gradients, double[][] hessians, int from, int to)
    {
        for (int i = from; i < to; i++)
        {
            double prediction = Math.Exp(raw[0][i]);
            gradients[0][i] = prediction - y[i];
            hessians[0][i] = prediction;
        }
    }

    protected override double Loss(double y, double[][] raw, int row) => Math.Exp(raw[0][row]) - y * raw[0][row];
}

/// <summary>Half the gamma deviance; the prediction is exp(raw score).</summary>
internal sealed class GammaObjective : BoostingObjective
{
    public override double[] InitialScores(double[] y, double[]? weights)
        => new[] { Math.Log(Math.Max(Mean(y, weights), 10 * WeightedOrder.Epsilon)) };

    public override void Derivatives(double[] y, double[][] raw, double[][] gradients, double[][] hessians, int from, int to)
    {
        for (int i = from; i < to; i++)
        {
            double ratio = y[i] * Math.Exp(-raw[0][i]);
            gradients[0][i] = 1 - ratio;
            hessians[0][i] = ratio;
        }
    }

    protected override double Loss(double y, double[][] raw, int row) => raw[0][row] + y * Math.Exp(-raw[0][row]);
}

/// <summary>Two-class log loss; y is 0 or 1 and the raw score is the log-odds of 1.</summary>
internal sealed class BinaryLogLossObjective : BoostingObjective
{
    public override double[] InitialScores(double[] y, double[]? weights)
    {
        double margin = 10 * WeightedOrder.Epsilon;
        double share = Math.Min(1 - margin, Math.Max(margin, Mean(y, weights)));
        return new[] { Math.Log(share / (1 - share)) };
    }

    public override void Derivatives(double[] y, double[][] raw, double[][] gradients, double[][] hessians, int from, int to)
    {
        for (int i = from; i < to; i++)
        {
            double score = raw[0][i];
            if (score > -37)
            {
                double inverse = Math.Exp(-score);
                gradients[0][i] = (1 - y[i] - y[i] * inverse) / (1 + inverse);
                hessians[0][i] = inverse / ((1 + inverse) * (1 + inverse));
            }
            else
            {
                double odds = Math.Exp(score);
                gradients[0][i] = odds - y[i];
                hessians[0][i] = odds;
            }
        }
    }

    // log(1 + exp(score)) - y * score, without overflow for a large score or cancellation for a small one.
    protected override double Loss(double y, double[][] raw, int row)
    {
        double score = raw[0][row];
        double odds = Math.Exp(-Math.Abs(score));
        double log = odds < 1e-8 ? odds : Math.Log(1 + odds);
        return Math.Max(score, 0) + log - y * score;
    }
}

/// <summary>Softmax log loss with one tree per class; y is the class index.</summary>
internal sealed class MulticlassLogLossObjective : BoostingObjective
{
    public MulticlassLogLossObjective(int classes) => Outputs = classes;

    public override int Outputs { get; }

    public override double[] InitialScores(double[] y, double[]? weights)
    {
        var scores = new double[Outputs];
        double total = 0;
        for (int i = 0; i < y.Length; i++)
        {
            double weight = weights is null ? 1 : weights[i];
            scores[(int)y[i]] += weight;
            total += weight;
        }

        double mean = 0;
        for (int k = 0; k < scores.Length; k++)
        {
            double share = Math.Min(1 - WeightedOrder.Epsilon, Math.Max(WeightedOrder.Epsilon, scores[k] / total));
            scores[k] = Math.Log(share);
            mean += scores[k] / scores.Length;
        }

        for (int k = 0; k < scores.Length; k++) scores[k] -= mean;
        return scores;
    }

    public override void Derivatives(double[] y, double[][] raw, double[][] gradients, double[][] hessians, int from, int to)
    {
        for (int i = from; i < to; i++)
        {
            double largest = Largest(raw, i);
            double sum = 0;
            for (int k = 0; k < raw.Length; k++)
            {
                double value = Math.Exp(raw[k][i] - largest);
                hessians[k][i] = value;
                sum += value;
            }

            int label = (int)y[i];
            for (int k = 0; k < raw.Length; k++)
            {
                double share = hessians[k][i] / sum;
                gradients[k][i] = k == label ? share - 1 : share;
                hessians[k][i] = share * (1 - share);
            }
        }
    }

    protected override double Loss(double y, double[][] raw, int row)
    {
        double largest = Largest(raw, row);
        double sum = 0;
        for (int k = 0; k < raw.Length; k++) sum += Math.Exp(raw[k][row] - largest);
        return largest + Math.Log(sum) - raw[(int)y][row];
    }

    private static double Largest(double[][] raw, int row)
    {
        double largest = raw[0][row];
        for (int k = 1; k < raw.Length; k++) largest = Math.Max(largest, raw[k][row]);
        return largest;
    }
}
