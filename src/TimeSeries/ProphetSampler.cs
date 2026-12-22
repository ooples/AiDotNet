namespace AiDotNet.TimeSeries;

/// <summary>Draws Prophet's coefficients from their posterior, as prophet does with <c>mcmc_samples</c>.</summary>
internal static class ProphetSampler
{
    internal const int Chains = 4;

    /// <summary>
    /// Runs four chains, each with half of <paramref name="samples"/> for the warm-up and half kept.
    /// </summary>
    /// <returns>The draws, one after another: the coefficients, then the noise. Null when cancelled.</returns>
    internal static double[][]? Draw(ProphetPosterior posterior, double[] mode, double noise, int samples, int seed, CancellationToken cancellation)
    {
        int count = posterior.Count;
        (double[][] normal, double[] pull, double[] residuals) = posterior.Linearise(mode);
        double squares = ProphetPosterior.Dot(residuals, residuals, 0);

        // The coefficients are strongly correlated (a rate and its later changes, say). The sampler works in coordinates
        // in which the curvature at the maximum is a unit matrix; that changes its speed, not what it draws from.
        double precision = 1.0 / (noise * noise);
        var factor = new double[count][];
        for (int a = 0; a < count; a++)
        {
            double[] row = factor[a] = new double[a + 1];
            for (int b = 0; b <= a; b++)
            {
                double value = precision * normal[a][b];
                if (a == b) value = value * (1.0 + 1e-12) + (posterior.IsChange(a) ? 0.5 / (posterior.LaplaceScale * posterior.LaplaceScale) : posterior.Ridge[a]);
                for (int c = 0; c < b; c++) value -= row[c] * factor[b][c];
                row[b] = a == b ? Math.Sqrt(Math.Max(value, 1e-300)) : value / factor[b][b];
            }
        }

        double noiseScale = Math.Sqrt(2.0 * posterior.Rows);

        // point = mode + inverse(factor transposed)·x
        double[] Point(double[] x)
        {
            var point = new double[count + 1];
            for (int a = count - 1; a >= 0; a--)
            {
                double value = x[a];
                for (int c = a + 1; c < count; c++) value -= factor[c][a] * point[c];
                point[a] = value / factor[a][a];
            }

            for (int a = 0; a < count; a++) point[a] += mode[a];
            point[count] = Math.Log(noise) + x[count] / noiseScale;
            return point;
        }

        double Density(double[] x, double[] gradient)
        {
            double[] point = Point(x);
            double density;
            if (posterior.IsLinear)
            {
                // The squared error of a linear curve is a quadratic form, whatever the number of rows.
                var step = new double[count];
                for (int a = 0; a < count; a++) step[a] = point[a] - mode[a];
                double error = squares, sigma = Math.Exp(point[count]), inverse = 1.0 / (sigma * sigma);
                for (int a = 0; a < count; a++)
                {
                    double along = ProphetPosterior.Dot(normal[a], step, 0);
                    error += step[a] * (along - 2.0 * pull[a]);
                    gradient[a] = inverse * (pull[a] - along);
                }

                density = posterior.Finish(point, gradient, error, sigma);
            }
            else
            {
                density = posterior.LogDensityGradient(point, gradient);
            }

            for (int a = 0; a < count; a++)
            {
                for (int c = 0; c < a; c++) gradient[a] -= factor[a][c] * gradient[c];
                gradient[a] /= factor[a][a];
            }

            gradient[count] /= noiseScale;
            return density;
        }

        int warmup = samples / 2;
        var chains = new double[Chains][][];
        Parallel.For(0, Chains, chain =>
        {
            var sampler = new NoUTurnSampler(Density, count + 1, RandomHelper.CreateSeededRandom(unchecked(seed * 7919 + chain)));
            chains[chain] = sampler.Run(new double[count + 1], warmup, samples - warmup, cancellation) ?? Array.Empty<double[]>();
        });

        if (Array.Exists(chains, chain => chain.Length == 0)) return null;
        return chains.SelectMany(chain => chain).Select(x =>
        {
            double[] point = Point(x);
            point[count] = Math.Exp(point[count]);
            return point;
        }).ToArray();
    }
}
