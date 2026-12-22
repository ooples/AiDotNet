namespace AiDotNet.TimeSeries;

/// <summary>
/// The mean squared forecast error of the exponential smoothing recursion together with its exact gradient, for a
/// gradient-based fit.
/// </summary>
/// <remarks>
/// <para>
/// The recursion is statsmodels' <c>ExponentialSmoothing</c>: with the damped trend d = φ b (additive) or b^φ
/// (multiplicative) and the basis g = level + d or level · d,
/// level' = α (y without its season) + (1 - α) g, trend' = β (level' - level, or level' / level) + (1 - β) d and
/// season' = γ (y without g) + (1 - γ) season.
/// </para>
/// <para>
/// The parameter vector holds α, β / α, γ / (1 - α) and φ, so a box of [0, 1] on the first three is exactly the region
/// statsmodels searches: β at most α and γ at most 1 - α.
/// </para>
/// <para>
/// The gradient is computed in reverse mode: one forward walk records the level and trend before each observation and
/// the seasonal factor each observation leaves, and one backward walk carries the error's sensitivity back through the
/// same steps. Both walks are linear in the series length whatever the number of parameters. Every buffer is allocated
/// once in the constructor; an evaluation allocates nothing.
/// </para>
/// </remarks>
internal sealed class HoltWintersObjective
{
    private readonly double[] _y;
    private readonly HoltWintersForm _form;
    private readonly int _period, _horizon, _stride;
    private readonly HoltWintersLayout _layout;
    private readonly HoltWintersPoint _fixed;

    private readonly double[] _seasonal, _startSeasonal;
    private readonly double[] _levelTape, _trendTape, _seasonTape, _seasonAdjoint, _startAdjoint;

    /// <summary>
    /// The objective over a parameter vector in which each quantity either has a position in
    /// <paramref name="layout"/> or is held at its value in <paramref name="held"/>.
    /// </summary>
    internal HoltWintersObjective(double[] y, HoltWintersForm form, int horizon, HoltWintersLayout layout, HoltWintersPoint held)
    {
        _y = y;
        _form = form;
        _period = form.Period;
        _horizon = Math.Max(horizon, 1);
        _layout = layout;
        _fixed = held;
        int n = y.Length;
        // Scoring every horizon from every observation costs n * horizon; on a long series the longer forecasts are
        // scored from evenly spaced observations instead, which keeps a fit linear in the series length.
        _stride = _horizon > 1 ? Math.Max(1, (int)((long)n * _horizon / HoltWintersEstimation.MaxScoredForecasts)) : 1;

        _seasonal = new double[_period];
        _startSeasonal = new double[_period];
        _levelTape = new double[n];
        _trendTape = new double[n];
        _seasonTape = new double[_period > 0 ? n : 0];
        _seasonAdjoint = new double[_period > 0 ? n : 0];
        _startAdjoint = new double[_period];
    }

    /// <summary>The objective without its gradient.</summary>
    internal double Value(double[] x) => Evaluate(x, null);

    /// <summary>The smoothing factors and starting state a parameter vector stands for.</summary>
    internal HoltWintersPoint Read(double[] x)
    {
        double alpha = At(x, _layout.Alpha, _fixed.Alpha);
        var seasonal = new double[_period];
        for (int k = 0; k < _period; k++) seasonal[k] = _layout.Seasonal >= 0 ? x[_layout.Seasonal + k] : _fixed.Seasonal[k];
        return new HoltWintersPoint
        {
            Alpha = alpha,
            Beta = _layout.Beta >= 0 ? alpha * x[_layout.Beta] : _fixed.Beta,
            Gamma = _layout.Gamma >= 0 ? (1.0 - alpha) * x[_layout.Gamma] : _fixed.Gamma,
            Phi = At(x, _layout.Phi, _fixed.Phi),
            Level = At(x, _layout.Level, _fixed.Level),
            Trend = At(x, _layout.Trend, _fixed.Trend),
            Seasonal = seasonal,
        };
    }

    private static double At(double[] x, int index, double held) => index >= 0 ? x[index] : held;

    /// <summary>
    /// The mean squared forecast error at <paramref name="x"/>, with its gradient written into
    /// <paramref name="gradient"/> (when given). Infinity when the walk leaves the finite numbers.
    /// </summary>
    internal double Evaluate(double[] x, double[]? gradient)
    {
        var y = _y;
        int n = y.Length;
        int period = _period;
        bool additive = _form.AdditiveSeason;
        bool hasTrend = _form.HasTrend, multiplicativeTrend = _form.MultiplicativeTrend;
        int horizon = _horizon, stride = _stride;

        double alpha = At(x, _layout.Alpha, _fixed.Alpha);
        double beta = _layout.Beta >= 0 ? alpha * x[_layout.Beta] : _fixed.Beta;
        double gamma = _layout.Gamma >= 0 ? (1.0 - alpha) * x[_layout.Gamma] : _fixed.Gamma;
        double phi = At(x, _layout.Phi, _fixed.Phi);
        double level = At(x, _layout.Level, _fixed.Level);
        double trend = At(x, _layout.Trend, _fixed.Trend);
        var seasonal = _seasonal;
        for (int k = 0; k < period; k++)
        {
            seasonal[k] = _layout.Seasonal >= 0 ? x[_layout.Seasonal + k] : _fixed.Seasonal[k];
            _startSeasonal[k] = seasonal[k];
        }

        double total = 0.0;
        long scored = 0;
        for (int t = 0; t < n; t++)
        {
            _levelTape[t] = level;
            _trendTape[t] = trend;
            double damped = HoltWintersEstimation.Damped(_form, trend, phi);
            double basis = HoltWintersEstimation.Combine(_form, level, damped);
            double season = period > 0 ? seasonal[t % period] : 0.0;
            double error = y[t] - (period <= 0 ? basis : additive ? basis + season : basis * season);
            total += error * error;
            scored++;

            if (horizon > 1 && t % stride == 0)
            {
                double exponent = phi, power = phi;
                for (int h = 2; h <= horizon && t + h - 1 < n; h++)
                {
                    power *= phi;
                    exponent += power;
                    int target = t + h - 1;
                    double aheadBasis = HoltWintersEstimation.Combine(_form, level, HoltWintersEstimation.Damped(_form, trend, exponent));
                    double ahead = period <= 0 ? aheadBasis
                        : additive ? aheadBasis + seasonal[target % period] : aheadBasis * seasonal[target % period];
                    total += (y[target] - ahead) * (y[target] - ahead);
                    scored++;
                }
            }

            double deseasoned = period <= 0 ? y[t] : additive ? y[t] - season : HoltWintersEstimation.Ratio(y[t], season);
            double newLevel = alpha * deseasoned + (1.0 - alpha) * basis;
            if (hasTrend)
            {
                double growth = multiplicativeTrend ? HoltWintersEstimation.Ratio(newLevel, level) : newLevel - level;
                trend = beta * growth + (1.0 - beta) * damped;
            }

            if (period > 0)
            {
                double written = gamma * (additive ? y[t] - basis : HoltWintersEstimation.Ratio(y[t], basis)) + (1.0 - gamma) * season;
                seasonal[t % period] = written;
                _seasonTape[t] = written;
            }

            level = newLevel;
        }

        double mean = scored > 0 ? total / scored : 0.0;
        if (double.IsNaN(mean) || double.IsInfinity(mean)) return double.PositiveInfinity;
        if (gradient is null) return mean;

        Array.Clear(gradient, 0, gradient.Length);
        if (scored == 0) return mean;

        // Backward: adjoints of the level and trend after each step, and of every factor an observation wrote.
        double errorWeight = 2.0 / scored;
        double levelAdjoint = 0.0, trendAdjoint = 0.0;
        double alphaAdjoint = 0.0, betaAdjoint = 0.0, gammaAdjoint = 0.0, phiAdjoint = 0.0;
        if (period > 0)
        {
            Array.Clear(_seasonAdjoint, 0, n);
            Array.Clear(_startAdjoint, 0, period);
        }

        for (int t = n - 1; t >= 0; t--)
        {
            double lv = _levelTape[t];
            double tr = _trendTape[t];
            double damped = HoltWintersEstimation.Damped(_form, tr, phi);
            double basis = HoltWintersEstimation.Combine(_form, lv, damped);
            int position = period > 0 ? t % period : 0;
            double season = period > 0 ? SeasonAt(t - period, position) : 0.0;
            double deseasoned = period <= 0 ? y[t] : additive ? y[t] - season : HoltWintersEstimation.Ratio(y[t], season);
            double newLevel = alpha * deseasoned + (1.0 - alpha) * basis;

            // Sensitivities of what this step produced: the next level, the next trend, the factor it wrote.
            double newLevelAdjoint = levelAdjoint;
            double levelGrad = 0.0, trendGrad = 0.0, dampedGrad = 0.0, basisGrad = 0.0, seasonGrad = 0.0;
            if (hasTrend)
            {
                double growth, growthAdjoint = beta * trendAdjoint;
                if (multiplicativeTrend)
                {
                    growth = HoltWintersEstimation.Ratio(newLevel, lv);
                    if (Math.Abs(lv) >= HoltWintersEstimation.VanishingDivisor)
                    {
                        newLevelAdjoint += growthAdjoint / lv;
                        levelGrad -= growthAdjoint * growth / lv;
                    }
                }
                else
                {
                    growth = newLevel - lv;
                    newLevelAdjoint += growthAdjoint;
                    levelGrad -= growthAdjoint;
                }

                dampedGrad += (1.0 - beta) * trendAdjoint;
                betaAdjoint += trendAdjoint * (growth - damped);
            }

            if (period > 0)
            {
                // factor' = γ r + (1 - γ) season, r = y - basis (or y / basis)
                double writtenAdjoint = _seasonAdjoint[t];
                double r = additive ? y[t] - basis : HoltWintersEstimation.Ratio(y[t], basis);
                double rAdjoint = gamma * writtenAdjoint;
                seasonGrad += (1.0 - gamma) * writtenAdjoint;
                gammaAdjoint += writtenAdjoint * (r - season);
                basisGrad += additive ? -rAdjoint : RatioDivisorDerivative(y[t], basis) * rAdjoint;
            }

            // level' = α deseasoned + (1 - α) basis
            double deseasonedAdjoint = alpha * newLevelAdjoint;
            basisGrad += (1.0 - alpha) * newLevelAdjoint;
            alphaAdjoint += newLevelAdjoint * (deseasoned - basis);
            if (period > 0)
            {
                seasonGrad += additive ? -deseasonedAdjoint : RatioDivisorDerivative(y[t], season) * deseasonedAdjoint;
            }

            // The one-step error.
            double prediction = period <= 0 ? basis : additive ? basis + season : basis * season;
            double predictionAdjoint = -errorWeight * (y[t] - prediction);
            basisGrad += period <= 0 || additive ? predictionAdjoint : predictionAdjoint * season;
            if (period > 0) seasonGrad += additive ? predictionAdjoint : predictionAdjoint * basis;

            // The multi-step forecasts made from this state.
            if (horizon > 1 && t % stride == 0)
            {
                // exponent = φ + φ² + … + φ^h, and its derivative in φ.
                double exponent = phi, power = phi, exponentSlope = 1.0, powerSlope = 1.0;
                for (int h = 2; h <= horizon && t + h - 1 < n; h++)
                {
                    powerSlope = powerSlope * phi + power;
                    power *= phi;
                    exponent += power;
                    exponentSlope += powerSlope;
                    int target = t + h - 1;
                    double aheadDamped = HoltWintersEstimation.Damped(_form, tr, exponent);
                    double aheadBasis = HoltWintersEstimation.Combine(_form, lv, aheadDamped);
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

                    if (!hasTrend)
                    {
                        levelGrad += aheadAdjoint;
                        continue;
                    }

                    levelGrad += multiplicativeTrend ? aheadAdjoint * aheadDamped : aheadAdjoint;
                    double aheadDampedAdjoint = multiplicativeTrend ? aheadAdjoint * lv : aheadAdjoint;
                    trendGrad += aheadDampedAdjoint * DampedTrendDerivative(tr, exponent, aheadDamped);
                    phiAdjoint += aheadDampedAdjoint * DampedExponentDerivative(tr, aheadDamped) * exponentSlope;
                }
            }

            // basis = level + damped, or level · damped
            if (hasTrend)
            {
                levelGrad += multiplicativeTrend ? basisGrad * damped : basisGrad;
                dampedGrad += multiplicativeTrend ? basisGrad * lv : basisGrad;
                trendGrad += dampedGrad * DampedTrendDerivative(tr, phi, damped);
                phiAdjoint += dampedGrad * DampedExponentDerivative(tr, damped);
            }
            else
            {
                levelGrad += basisGrad;
            }

            if (period > 0) AddSeasonAdjoint(t - period, position, seasonGrad);
            levelAdjoint = levelGrad;
            trendAdjoint = trendGrad;
        }

        // β = α · x[beta] and γ = (1 - α) · x[gamma].
        if (_layout.Beta >= 0)
        {
            alphaAdjoint += betaAdjoint * x[_layout.Beta];
            gradient[_layout.Beta] = betaAdjoint * alpha;
        }

        if (_layout.Gamma >= 0)
        {
            alphaAdjoint -= gammaAdjoint * x[_layout.Gamma];
            gradient[_layout.Gamma] = gammaAdjoint * (1.0 - alpha);
        }

        if (_layout.Alpha >= 0) gradient[_layout.Alpha] = alphaAdjoint;
        if (_layout.Phi >= 0) gradient[_layout.Phi] = phiAdjoint;
        if (_layout.Level >= 0) gradient[_layout.Level] = levelAdjoint;
        if (_layout.Trend >= 0) gradient[_layout.Trend] = trendAdjoint;
        if (_layout.Seasonal >= 0)
        {
            for (int k = 0; k < period; k++) gradient[_layout.Seasonal + k] = _startAdjoint[k];
        }

        return mean;
    }

    // d(damped)/d(trend) and d(damped)/d(exponent) for damped = exponent · trend, or trend ^ exponent.
    private double DampedTrendDerivative(double trend, double exponent, double damped)
        => !_form.MultiplicativeTrend ? exponent : trend != 0.0 ? exponent * damped / trend : 0.0;

    private double DampedExponentDerivative(double trend, double damped)
        => !_form.MultiplicativeTrend ? trend : trend > 0.0 ? damped * Math.Log(trend) : 0.0;

    // The factor of `position` as observation t read it: what observation `source` wrote, or the starting value.
    private double SeasonAt(int source, int position) => source >= 0 ? _seasonTape[source] : _startSeasonal[position];

    private void AddSeasonAdjoint(int source, int position, double adjoint)
    {
        if (source >= 0) _seasonAdjoint[source] += adjoint;
        else _startAdjoint[position] += adjoint;
    }

    // -(value / divisor) / divisor rather than -value / divisor²: the square can underflow (or overflow) where the
    // quotient the forward pass used is finite.
    private static double RatioDivisorDerivative(double value, double divisor)
        => Math.Abs(divisor) < HoltWintersEstimation.VanishingDivisor ? 0.0 : -(value / divisor) / divisor;
}
