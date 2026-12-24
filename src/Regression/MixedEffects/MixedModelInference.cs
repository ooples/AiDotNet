namespace AiDotNet.Regression.MixedEffects;

/// <summary>
/// What a fitted mixed model reports about its estimates: standard errors, confidence intervals and correlations.
/// </summary>
internal static class MixedModelInference<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The variance components of the residual and of every term.
    /// </summary>
    /// <param name="errors">Standard errors of the residual variance and of the diagonal of D, or null to report none.</param>
    /// <param name="bounded">
    /// True gives the interval of a variance on the logarithmic scale, whose limits stay positive. False gives estimate plus
    /// or minus the quantile times the standard error, which also exists for a negative estimate.
    /// </param>
    [AiDotNet.Attributes.ScalarKernel("Reads one variance for each random-effect term.")]
    public static VarianceDecomposition<T> Components(
        IReadOnlyList<RandomEffect<T>> effects, T residual, (double Sigma2, double[] Variances)? errors, double level, bool bounded)
    {
        var decomposition = new VarianceDecomposition<T>
        {
            ResidualVariance = Component("Residual", residual, errors?.Sigma2, level, bounded),
        };
        int offset = 0;
        foreach (var effect in effects)
        {
            var covariance = effect.CovarianceMatrix;
            var component = Component(
                effect.Name, covariance is null ? NumOps.Zero : covariance[0, 0], errors?.Variances[offset], level, bounded);
            component.CovarianceMatrix = covariance;
            component.CorrelationMatrix = covariance is null ? null : Correlations(covariance);
            decomposition.RandomEffectVariances.Add(component);
            offset += effect.Dimension;
        }

        return decomposition;
    }

    /// <summary>The estimates plus and minus the normal quantile of the level times the standard errors.</summary>
    public static (Vector<T> Lower, Vector<T> Upper) Intervals(Vector<T> estimates, Vector<T> standardErrors, double level)
    {
        var engine = AiDotNetEngine.Current;
        var width = engine.Multiply(standardErrors, NumOps.FromDouble(Quantile(level)));
        return (engine.Subtract(estimates, width), engine.Add(estimates, width));
    }

    private static double Quantile(double level) => StatisticalSpecialFunctions.InverseNormal(0.5 * (1.0 + level));

    private static VarianceComponent<T> Component(string name, T variance, double? error, double level, bool bounded)
    {
        var component = new VarianceComponent<T>(name) { Variance = variance };
        if (error is not double standardError) return component;

        double estimate = NumOps.ToDouble(variance);
        double width = Quantile(level) * standardError;
        component.StandardError = NumOps.FromDouble(standardError);
        component.ConfidenceIntervalLower = NumOps.FromDouble(bounded ? estimate * Math.Exp(-width / estimate) : estimate - width);
        component.ConfidenceIntervalUpper = NumOps.FromDouble(bounded ? estimate * Math.Exp(width / estimate) : estimate + width);
        return component;
    }

    [AiDotNet.Attributes.ScalarKernel("Scales the entries of a q x q covariance matrix (q random effects, a handful).")]
    private static Matrix<T> Correlations(Matrix<T> covariance)
    {
        int q = covariance.Rows;
        var result = Matrix<T>.CreateIdentity(q);
        for (int i = 0; i < q; i++)
        {
            for (int j = 0; j < q; j++)
            {
                double scale = Math.Sqrt(NumOps.ToDouble(covariance[i, i]) * NumOps.ToDouble(covariance[j, j]));
                if (i != j) result[i, j] = NumOps.FromDouble(NumOps.ToDouble(covariance[i, j]) / scale);
            }
        }

        return result;
    }
}
