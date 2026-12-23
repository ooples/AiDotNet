namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// The deviation loss of Pang, Shen and van den Hengel (2019), equations 5 to 7.
/// </summary>
/// <remarks>
/// A score's deviation is its distance from the mean of a sample of normal reference scores, in their standard deviations.
/// Rows without a label are pulled to deviation 0, and labeled anomalies are pushed to at least the margin.
/// </remarks>
internal static class DeviationLoss
{
    /// <summary>The mean and standard deviation of reference scores drawn from the standard normal distribution.</summary>
    internal static (double Mean, double Deviation) Reference(int count, Random random)
    {
        double mean = 0.0;
        double squares = 0.0;
        for (int i = 1; i <= count; i++)
        {
            // Box and Muller's method; 1 - NextDouble() is never 0
            double score = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
            double step = score - mean;
            mean += step / i;
            squares += step * (score - mean);
        }

        return (mean, Math.Sqrt(squares / count));
    }

    /// <summary>The mean loss of a batch and its gradient by the scores.</summary>
    /// <param name="scores">The network's scores.</param>
    /// <param name="anomalies">Which of the rows are labeled anomalies.</param>
    /// <param name="mean">The mean of the reference scores.</param>
    /// <param name="deviation">The standard deviation of the reference scores.</param>
    /// <param name="margin">The deviation that labeled anomalies should reach.</param>
    internal static (double Loss, double[] Gradient) Evaluate(double[] scores, bool[] anomalies, double mean, double deviation,
        double margin)
    {
        var gradient = new double[scores.Length];
        double slope = 1.0 / (deviation * scores.Length);
        double total = 0.0;
        for (int i = 0; i < scores.Length; i++)
        {
            double distance = (scores[i] - mean) / deviation;
            if (!anomalies[i])
            {
                total += Math.Abs(distance);
                gradient[i] = slope * Math.Sign(distance);
            }
            else if (distance < margin)
            {
                total += margin - distance;
                gradient[i] = -slope;
            }
        }

        return (total / scores.Length, gradient);
    }
}
