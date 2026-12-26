namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// The disturbance of the post-nonlinear model x = f2(f1(parents) + e), estimated as e = l2(x) - l1(parents) by the
/// constrained nonlinear ICA of Zhang and Hyvarinen (2009), Section 3.
/// </summary>
/// <remarks>
/// Minimizing the mutual information of the parents and e is the same as maximizing E log p(e) + E log |l2'(x)|. As in
/// the paper, l1 and l2 are multi-layer perceptrons learned by gradient ascent. l2 is a sum of increasing units, which
/// makes it invertible, and the density of e is a mixture of Gaussians learned with them. Only the shape of e matters,
/// so e is standardized; the likelihood then has no free scale along which it could grow without bound.
/// </remarks>
internal static class PostNonlinearFit
{
    private const int Units = 10;
    private const int Components = 5;
    private const int Iterations = 2000;
    private const double LearningRate = 0.01;
    private const double WeightDecay = 1e-3;

    /// <summary>
    /// The narrowest mixture component, relative to the standard deviation of the disturbance. Without a bound a
    /// component can collapse onto one sample.
    /// </summary>
    private const double NarrowestComponent = 0.1;

    /// <summary>The estimated disturbance of every sample.</summary>
    /// <param name="effect">The effect, standardized.</param>
    /// <param name="parents">Its hypothetical parents, standardized.</param>
    /// <param name="random">The source of the initial weights.</param>
    public static double[] Disturbance(double[] effect, double[][] parents, Random random)
    {
        var parameters = new Parameters(parents.Length, random);
        var gradient = new double[parameters.Values.Length];
        var first = new double[gradient.Length];
        var second = new double[gradient.Length];
        var disturbance = new double[effect.Length];
        var best = new double[effect.Length];
        double highest = double.NegativeInfinity;
        for (int step = 1; step <= Iterations; step++)
        {
            Array.Clear(gradient, 0, gradient.Length);
            double objective = Ascent(effect, parents, parameters, gradient, disturbance);
            if (objective > highest)
            {
                highest = objective;
                Array.Copy(disturbance, best, best.Length);
            }

            double rate = LearningRate * Math.Sqrt(1 - Math.Pow(0.999, step)) / (1 - Math.Pow(0.9, step));
            for (int i = 0; i < gradient.Length; i++)
            {
                first[i] = (0.9 * first[i]) + (0.1 * gradient[i]);
                second[i] = (0.999 * second[i]) + (0.001 * gradient[i] * gradient[i]);
                parameters.Values[i] += rate * first[i] / (Math.Sqrt(second[i]) + 1e-8);
            }
        }

        return best;
    }

    /// <summary>
    /// Writes the standardized disturbance, adds the gradient of the penalized mean log-likelihood and returns that
    /// likelihood.
    /// </summary>
    private static double Ascent(double[] effect, double[][] parents, Parameters p, double[] gradient,
        double[] disturbance)
    {
        int n = effect.Length;
        var values = p.Values;
        var outer = new double[n * Units];
        var inner = new double[n * Units];
        var slopes = new double[n];
        double linear = Softplus(values[p.OuterLinear]);
        double mean = 0;
        for (int i = 0; i < n; i++)
        {
            double estimate = linear * effect[i];
            slopes[i] = linear;
            for (int k = 0; k < Units; k++)
            {
                double height = Softplus(values[p.OuterHeight + k]), steepness = Softplus(values[p.OuterSlope + k]);
                double unit = Math.Tanh((steepness * effect[i]) + values[p.OuterShift + k]);
                outer[(i * Units) + k] = unit;
                estimate += height * unit;
                slopes[i] += height * steepness * (1 - (unit * unit));

                double input = values[p.InnerShift + k];
                for (int c = 0; c < parents.Length; c++) input += values[p.InnerWeight + (c * Units) + k] * parents[c][i];
                inner[(i * Units) + k] = Math.Tanh(input);
                estimate -= values[p.InnerHeight + k] * inner[(i * Units) + k];
            }

            for (int c = 0; c < parents.Length; c++) estimate -= values[p.InnerLinear + c] * parents[c][i];
            disturbance[i] = estimate;
            mean += estimate / n;
        }

        double variance = 1e-12;
        for (int i = 0; i < n; i++) variance += (disturbance[i] - mean) * (disturbance[i] - mean) / n;
        double deviation = Math.Sqrt(variance);
        for (int i = 0; i < n; i++) disturbance[i] = (disturbance[i] - mean) / deviation;

        double objective = MixtureLogDensity(disturbance, p, gradient, out double[] score) - Math.Log(deviation);
        double meanScore = 0, radial = 0;
        for (int i = 0; i < n; i++)
        {
            objective += Math.Log(slopes[i]) / n;
            meanScore += score[i] / n;
            radial += score[i] * disturbance[i] / n;
        }

        for (int i = 0; i < n; i++)
        {
            // Through the mean and the deviation of the standardization, and through its log-determinant.
            double toEstimate = (score[i] - meanScore - ((radial + 1) * disturbance[i])) / (deviation * n);
            double toSlope = 1 / (slopes[i] * n);
            gradient[p.OuterLinear] += ((toEstimate * effect[i]) + toSlope) * SoftplusSlope(values[p.OuterLinear]);
            for (int k = 0; k < Units; k++)
            {
                double height = Softplus(values[p.OuterHeight + k]), steepness = Softplus(values[p.OuterSlope + k]);
                double unit = outer[(i * Units) + k], derivative = 1 - (unit * unit);
                gradient[p.OuterHeight + k] += ((toEstimate * unit) + (toSlope * steepness * derivative))
                    * SoftplusSlope(values[p.OuterHeight + k]);
                double toInput = height * derivative * (toEstimate - (2 * toSlope * steepness * unit));
                gradient[p.OuterShift + k] += toInput;
                gradient[p.OuterSlope + k] += ((toInput * effect[i]) + (toSlope * height * derivative))
                    * SoftplusSlope(values[p.OuterSlope + k]);

                double hidden = inner[(i * Units) + k];
                gradient[p.InnerHeight + k] -= toEstimate * hidden;
                double toHidden = -toEstimate * values[p.InnerHeight + k] * (1 - (hidden * hidden));
                gradient[p.InnerShift + k] += toHidden;
                for (int c = 0; c < parents.Length; c++)
                    gradient[p.InnerWeight + (c * Units) + k] += toHidden * parents[c][i];
            }

            for (int c = 0; c < parents.Length; c++) gradient[p.InnerLinear + c] -= toEstimate * parents[c][i];
        }

        for (int k = p.InnerHeight; k < p.InnerLinear; k++)
        {
            objective -= 0.5 * WeightDecay * values[k] * values[k];
            gradient[k] -= WeightDecay * values[k];
        }

        return objective;
    }

    /// <summary>
    /// The mean log-density of the mixture, whose parameter gradients are added, and its derivative with respect to every
    /// sample (times the number of samples).
    /// </summary>
    private static double MixtureLogDensity(double[] samples, Parameters p, double[] gradient, out double[] score)
    {
        int n = samples.Length;
        var values = p.Values;
        score = new double[n];
        var weight = new double[Components];
        var width = new double[Components];
        var joint = new double[Components];
        double total = 0, sum = 0;
        for (int c = 0; c < Components; c++) total += weight[c] = Math.Exp(values[p.MixtureWeight + c]);
        for (int c = 0; c < Components; c++)
        {
            weight[c] /= total;
            width[c] = NarrowestComponent + Softplus(values[p.MixtureWidth + c]);
        }

        for (int i = 0; i < n; i++)
        {
            double largest = double.NegativeInfinity;
            for (int c = 0; c < Components; c++)
            {
                double distance = (samples[i] - values[p.MixtureMean + c]) / width[c];
                joint[c] = Math.Log(weight[c]) - Math.Log(width[c]) - (0.5 * distance * distance);
                largest = Math.Max(largest, joint[c]);
            }

            double density = 0;
            for (int c = 0; c < Components; c++) density += joint[c] = Math.Exp(joint[c] - largest);
            sum += largest + Math.Log(density) - (0.5 * Math.Log(2 * Math.PI));
            for (int c = 0; c < Components; c++)
            {
                double share = joint[c] / density;
                double distance = (samples[i] - values[p.MixtureMean + c]) / width[c];
                score[i] -= share * distance / width[c];
                gradient[p.MixtureWeight + c] += (share - weight[c]) / n;
                gradient[p.MixtureMean + c] += share * distance / width[c] / n;
                gradient[p.MixtureWidth + c] += share * ((distance * distance) - 1) / width[c] / n
                    * SoftplusSlope(values[p.MixtureWidth + c]);
            }
        }

        return sum / n;
    }

    private static double Softplus(double x) => x > 30 ? x : Math.Log(1 + Math.Exp(x));

    private static double SoftplusSlope(double x) => 1 / (1 + Math.Exp(-x));

    /// <summary>All parameters in one array, with the offset of each group.</summary>
    private sealed class Parameters
    {
        public Parameters(int parents, Random random)
        {
            OuterLinear = 0;
            OuterHeight = 1;
            OuterSlope = OuterHeight + Units;
            OuterShift = OuterSlope + Units;
            InnerHeight = OuterShift + Units;
            InnerWeight = InnerHeight + Units;
            InnerShift = InnerWeight + (parents * Units);
            InnerLinear = InnerShift + Units;
            MixtureWeight = InnerLinear + parents;
            MixtureMean = MixtureWeight + Components;
            MixtureWidth = MixtureMean + Components;
            Values = new double[MixtureWidth + Components];

            // l2 starts close to the identity and l1 close to zero.
            Values[OuterLinear] = 0.5;
            for (int k = 0; k < Units; k++)
            {
                Values[OuterHeight + k] = -3;
                Values[OuterSlope + k] = 0.5;
                Values[OuterShift + k] = (4 * random.NextDouble()) - 2;
                Values[InnerHeight + k] = 0.2 * (random.NextDouble() - 0.5);
                Values[InnerShift + k] = (2 * random.NextDouble()) - 1;
                for (int c = 0; c < parents; c++) Values[InnerWeight + (c * Units) + k] = (2 * random.NextDouble()) - 1;
            }

            for (int c = 0; c < Components; c++)
            {
                Values[MixtureMean + c] = (3.0 * c / (Components - 1)) - 1.5;
                Values[MixtureWidth + c] = 0;
            }
        }

        public double[] Values { get; }

        public int OuterLinear { get; }

        public int OuterHeight { get; }

        public int OuterSlope { get; }

        public int OuterShift { get; }

        public int InnerHeight { get; }

        public int InnerWeight { get; }

        public int InnerShift { get; }

        public int InnerLinear { get; }

        public int MixtureWeight { get; }

        public int MixtureMean { get; }

        public int MixtureWidth { get; }
    }
}
