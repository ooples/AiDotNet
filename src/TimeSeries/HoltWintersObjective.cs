namespace AiDotNet.TimeSeries;

/// <summary>
/// The mean squared forecast error of the level, trend and seasonal recursion
/// (<see cref="HoltWintersEstimation.Run"/>) together with its exact gradient, for a gradient-based fit.
/// </summary>
/// <remarks>
/// <para>
/// The gradient is computed in reverse mode: one forward walk records the level and trend before each observation
/// and the seasonal factor each observation leaves, and one backward walk carries the error's sensitivity back
/// through the same steps. Both walks are O(n) whatever the number of parameters (17 for a monthly season with a
/// trend), where finite differences or forward-mode derivatives cost one walk, or one walk's worth of work, per
/// parameter.
/// </para>
/// <para>
/// A factor of the season is read at observation t as the value the last observation in its position left
/// (<c>t - m</c>, or for the multi-step forecasts the latest earlier observation in that position), or as its
/// starting value when no observation has touched it yet; so the record of what each observation wrote is enough to
/// reconstruct every value the forward walk read, and each written value has its own sensitivity.
/// </para>
/// <para>
/// Every buffer is allocated once in the constructor; an evaluation allocates nothing. The forward walk performs
/// the same operations in the same order as <see cref="HoltWintersEstimation.Run"/>, so its value is identical.
/// </para>
/// </remarks>
internal sealed class HoltWintersObjective
{
    private readonly double[] _y;
    private readonly bool _useTrend;
    private readonly bool _additive;
    private readonly int _period;
    private readonly int _horizon;
    private readonly int _stride;

    private readonly int _alphaIndex, _betaIndex, _gammaIndex, _levelIndex, _trendIndex, _seasonalIndex;
    private readonly double _fixedAlpha, _fixedBeta, _fixedGamma, _fixedLevel, _fixedTrend;
    private readonly double[] _fixedSeasonal;

    private readonly double[] _seasonal, _startSeasonal;
    private readonly double[] _levelTape, _trendTape, _seasonTape, _seasonAdjoint, _startAdjoint;

    /// <summary>
    /// The objective over a parameter vector in which each quantity either has a position (an index of at least 0)
    /// or is held at its fixed value (index -1).
    /// </summary>
    internal HoltWintersObjective(
        double[] y, bool useTrend, int period, int horizon, bool additive,
        int alphaIndex, int betaIndex, int gammaIndex, int levelIndex, int trendIndex, int seasonalIndex,
        double fixedAlpha, double fixedBeta, double fixedGamma, double fixedLevel, double fixedTrend,
        double[] fixedSeasonal)
    {
        _y = y;
        _useTrend = useTrend;
        _period = Math.Max(period, 0);
        _horizon = Math.Max(horizon, 1);
        _additive = additive;
        int n = y.Length;
        _stride = _horizon > 1 ? Math.Max(1, (int)((long)n * _horizon / HoltWintersEstimation.MaxScoredForecasts)) : 1;

        _alphaIndex = alphaIndex;
        _betaIndex = useTrend ? betaIndex : -1;
        _gammaIndex = _period > 0 ? gammaIndex : -1;
        _levelIndex = levelIndex;
        _trendIndex = useTrend ? trendIndex : -1;
        _seasonalIndex = _period > 0 ? seasonalIndex : -1;
        _fixedAlpha = fixedAlpha;
        _fixedBeta = fixedBeta;
        _fixedGamma = fixedGamma;
        _fixedLevel = fixedLevel;
        _fixedTrend = useTrend ? fixedTrend : 0.0;
        _fixedSeasonal = fixedSeasonal;

        _seasonal = new double[_period];
        _startSeasonal = new double[_period];
        _levelTape = new double[n];
        _trendTape = new double[n];
        _seasonTape = new double[_period > 0 ? n : 0];
        _seasonAdjoint = new double[_period > 0 ? n : 0];
        _startAdjoint = new double[_period];
    }

    /// <summary>The objective without its gradient: the same value <see cref="HoltWintersEstimation.Run"/> returns.</summary>
    internal double Value(double[] x) => Evaluate(x, null);

    /// <summary>
    /// The mean squared forecast error at <paramref name="x"/>, with its gradient written into
    /// <paramref name="gradient"/> (when given). Infinity when the walk leaves the finite numbers.
    /// </summary>
    internal double Evaluate(double[] x, double[]? gradient)
    {
        var y = _y;
        int n = y.Length;
        int period = _period;
        bool additive = _additive;
        bool useTrend = _useTrend;
        int horizon = _horizon;
        int stride = _stride;

        double alpha = _alphaIndex >= 0 ? x[_alphaIndex] : _fixedAlpha;
        double beta = _betaIndex >= 0 ? x[_betaIndex] : _fixedBeta;
        double gamma = _gammaIndex >= 0 ? x[_gammaIndex] : _fixedGamma;
        double level = _levelIndex >= 0 ? x[_levelIndex] : _fixedLevel;
        double trend = _trendIndex >= 0 ? x[_trendIndex] : _fixedTrend;
        var seasonal = _seasonal;
        for (int k = 0; k < period; k++)
        {
            seasonal[k] = _seasonalIndex >= 0 ? x[_seasonalIndex + k] : _fixedSeasonal[k];
            _startSeasonal[k] = seasonal[k];
        }

        // Forward: HoltWintersEstimation.Run, recording the state each observation saw and the factor it wrote.
        double total = 0.0;
        long scored = 0;
        for (int t = 0; t < n; t++)
        {
            _levelTape[t] = level;
            _trendTape[t] = trend;
            double basis = level + trend;
            double season = period > 0 ? seasonal[t % period] : (additive ? 0.0 : 1.0);
            double prediction = additive ? basis + season : basis * season;
            double error = y[t] - prediction;
            total += error * error;
            scored++;

            if (horizon > 1 && t % stride == 0)
            {
                for (int h = 2; h <= horizon && t + h - 1 < n; h++)
                {
                    int target = t + h - 1;
                    double aheadBasis = level + h * trend;
                    double ahead = period <= 0 ? aheadBasis
                        : additive ? aheadBasis + seasonal[target % period] : aheadBasis * seasonal[target % period];
                    total += (y[target] - ahead) * (y[target] - ahead);
                    scored++;
                }
            }

            double deseasoned = period <= 0 ? y[t] : additive ? y[t] - season : Ratio(y[t], season);
            double newLevel = alpha * deseasoned + (1.0 - alpha) * basis;
            if (useTrend) trend = beta * (newLevel - level) + (1.0 - beta) * trend;
            if (period > 0)
            {
                double written = gamma * (additive ? y[t] - basis : Ratio(y[t], basis)) + (1.0 - gamma) * season;
                seasonal[t % period] = written;
                _seasonTape[t] = written;
            }

            level = newLevel;
        }

        double mean = scored > 0 ? total / scored : 0.0;
        if (double.IsNaN(mean) || double.IsInfinity(mean))
        {
            return double.PositiveInfinity;
        }

        if (gradient is null)
        {
            return mean;
        }

        Array.Clear(gradient, 0, gradient.Length);
        if (scored == 0)
        {
            return mean;
        }

        // Backward: adjoints of the level and trend after each step, and of every factor an observation wrote.
        double errorWeight = 2.0 / scored;
        double levelAdjoint = 0.0, trendAdjoint = 0.0;
        double alphaAdjoint = 0.0, betaAdjoint = 0.0, gammaAdjoint = 0.0;
        if (period > 0)
        {
            Array.Clear(_seasonAdjoint, 0, n);
            Array.Clear(_startAdjoint, 0, period);
        }

        for (int t = n - 1; t >= 0; t--)
        {
            double lv = _levelTape[t];
            double tr = _trendTape[t];
            double basis = lv + tr;
            int position = period > 0 ? t % period : 0;
            double season = period > 0 ? SeasonAt(t - period, position) : (additive ? 0.0 : 1.0);
            double deseasoned = period <= 0 ? y[t] : additive ? y[t] - season : Ratio(y[t], season);
            double newLevel = alpha * deseasoned + (1.0 - alpha) * basis;

            // Sensitivities of what this step produced: the next level, the next trend, the factor it wrote.
            double newLevelAdjoint = levelAdjoint;
            double levelGrad = 0.0, trendGrad = 0.0, basisGrad = 0.0, seasonGrad = 0.0;
            if (useTrend)
            {
                // trend' = beta * (level' - level) + (1 - beta) * trend
                newLevelAdjoint += beta * trendAdjoint;
                levelGrad -= beta * trendAdjoint;
                trendGrad += (1.0 - beta) * trendAdjoint;
                betaAdjoint += trendAdjoint * ((newLevel - lv) - tr);
            }
            else
            {
                trendGrad += trendAdjoint;
            }

            if (period > 0)
            {
                // factor' = gamma * r + (1 - gamma) * season, r = y - basis (or y / basis)
                double writtenAdjoint = _seasonAdjoint[t];
                double r = additive ? y[t] - basis : Ratio(y[t], basis);
                double rAdjoint = gamma * writtenAdjoint;
                seasonGrad += (1.0 - gamma) * writtenAdjoint;
                gammaAdjoint += writtenAdjoint * (r - season);
                basisGrad += additive ? -rAdjoint : RatioDivisorDerivative(y[t], basis) * rAdjoint;
            }

            // level' = alpha * deseasoned + (1 - alpha) * basis
            double deseasonedAdjoint = alpha * newLevelAdjoint;
            basisGrad += (1.0 - alpha) * newLevelAdjoint;
            alphaAdjoint += newLevelAdjoint * (deseasoned - basis);
            if (period > 0)
            {
                seasonGrad += additive ? -deseasonedAdjoint : RatioDivisorDerivative(y[t], season) * deseasonedAdjoint;
            }

            // The one-step error.
            double prediction = additive ? basis + season : basis * season;
            double predictionAdjoint = -errorWeight * (y[t] - prediction);
            basisGrad += additive ? predictionAdjoint : predictionAdjoint * season;
            if (period > 0) seasonGrad += additive ? predictionAdjoint : predictionAdjoint * basis;

            // The multi-step forecasts made from this state.
            if (horizon > 1 && t % stride == 0)
            {
                for (int h = 2; h <= horizon && t + h - 1 < n; h++)
                {
                    int target = t + h - 1;
                    double aheadBasis = lv + h * tr;
                    double aheadAdjoint;
                    if (period > 0)
                    {
                        int targetPosition = target % period;
                        // The latest observation before t in the target's position (t - period when it is t's own).
                        int back = (h - 1) % period;
                        int source = t - (back == 0 ? period : period - back);
                        double factor = SeasonAt(source, targetPosition);
                        double ahead = additive ? aheadBasis + factor : aheadBasis * factor;
                        double forecastAdjoint = -errorWeight * (y[target] - ahead);
                        aheadAdjoint = additive ? forecastAdjoint : forecastAdjoint * factor;
                        AddSeasonAdjoint(source, targetPosition, additive ? forecastAdjoint : forecastAdjoint * aheadBasis);
                    }
                    else
                    {
                        aheadAdjoint = -errorWeight * (y[target] - aheadBasis);
                    }

                    levelGrad += aheadAdjoint;
                    trendGrad += h * aheadAdjoint;
                }
            }

            // basis = level + trend
            levelGrad += basisGrad;
            trendGrad += basisGrad;
            if (period > 0) AddSeasonAdjoint(t - period, position, seasonGrad);

            levelAdjoint = levelGrad;
            trendAdjoint = trendGrad;
        }

        if (_alphaIndex >= 0) gradient[_alphaIndex] = alphaAdjoint;
        if (_betaIndex >= 0) gradient[_betaIndex] = betaAdjoint;
        if (_gammaIndex >= 0) gradient[_gammaIndex] = gammaAdjoint;
        if (_levelIndex >= 0) gradient[_levelIndex] = levelAdjoint;
        if (_trendIndex >= 0) gradient[_trendIndex] = trendAdjoint;
        if (_seasonalIndex >= 0)
        {
            for (int k = 0; k < period; k++) gradient[_seasonalIndex + k] = _startAdjoint[k];
        }

        return mean;
    }

    // The factor of `position` as observation t read it: what observation `source` wrote, or the starting value.
    private double SeasonAt(int source, int position) => source >= 0 ? _seasonTape[source] : _startSeasonal[position];

    private void AddSeasonAdjoint(int source, int position, double adjoint)
    {
        if (source >= 0) _seasonAdjoint[source] += adjoint;
        else _startAdjoint[position] += adjoint;
    }

    // value / divisor as HoltWintersEstimation computes it, and its derivative in the divisor.
    private static double Ratio(double value, double divisor) => Math.Abs(divisor) < 1e-300 ? 1.0 : value / divisor;

    // -(value / divisor) / divisor rather than -value / divisor^2: the square can underflow (or overflow) where the
    // quotient the forward pass used is finite.
    private static double RatioDivisorDerivative(double value, double divisor)
        => Math.Abs(divisor) < 1e-300 ? 0.0 : -(value / divisor) / divisor;
}
