using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SurvivalAnalysis;

/// <summary>
/// Regression tests for issue #2967, on lifelines' rossi data with every model at its DEFAULT settings: the Cox
/// fit against statsmodels PHReg (ties="breslow"), the AFT fits against lifelines' WeibullAFTFitter and
/// LogNormalAFTFitter (the same MLE, recomputed with scipy), and DeepHit's survival past the last bin.
/// </summary>
public class SurvivalReferenceIssue2967Tests
{
    [Fact(Timeout = 120000)]
    public async Task Cox_DefaultFit_MatchesStatsmodelsBreslow()
    {
        await Task.Yield();
        var (x, weeks, arrests) = RossiRecidivismData.Load();

        // The default fit used to diverge (age -7.751, paro -5.401, ...).
        var cox = new CoxProportionalHazards<double>();
        cox.FitSurvival(x, weeks, arrests);
        var coefficients = cox.GetCoefficients();
        Assert.NotNull(coefficients);

        // statsmodels PHReg(week, X, status=arrest, ties="breslow").fit().params
        double[] expected = { -0.379022, -0.057246, 0.314130, -0.151115, -0.432783, -0.084983, 0.091112 };
        for (int j = 0; j < expected.Length; j++)
        {
            Assert.Equal(expected[j], coefficients is null ? double.NaN : coefficients[j], 5);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task LogNormalAFT_DefaultFit_MatchesLifelines()
    {
        await Task.Yield();
        var (x, weeks, arrests) = RossiRecidivismData.Load();

        // The fixed-step ascent diverged: sigma 280.5 and a median of 2e-308 for row 0.
        var model = new LogNormalAFT<double>();
        model.FitSurvival(x, weeks, arrests);

        // lifelines LogNormalAFTFitter: Intercept 4.2675, sigma exp(0.2582) = 1.2946, fin 0.3428.
        Assert.Equal(4.267666, model.Intercept, 4);
        Assert.Equal(1.294570, model.Scale, 4);
        double[] expected = { 0.342848, 0.027202, -0.363160, 0.268132, 0.460353, 0.055879, -0.065518 };
        var coefficients = model.Coefficients;
        Assert.NotNull(coefficients);
        for (int j = 0; j < expected.Length; j++)
        {
            Assert.Equal(expected[j], coefficients is null ? double.NaN : coefficients[j], 4);
        }

        // Median survival of row 0: exp(eta) = 89.86 weeks.
        var median = model.Predict(Rows(x, 1));
        Assert.Equal(89.8626, median[0], 2);
    }

    [Fact(Timeout = 120000)]
    public async Task WeibullAFT_DefaultFit_ReachesTheLifelinesMle()
    {
        await Task.Yield();
        var (x, weeks, arrests) = RossiRecidivismData.Load();

        // With the default 100 iterations of first-order ascent, fin came out 0.022 instead of 0.272.
        var model = new WeibullAFT<double>();
        model.FitSurvival(x, weeks, arrests);

        // lifelines WeibullAFTFitter: Intercept 3.990, sigma 0.7124, fin 0.272, age 0.0407, prio -0.0658.
        Assert.Equal(3.990135, model.Intercept, 4);
        Assert.Equal(0.712405, model.Scale, 4);
        double[] expected = { 0.272163, 0.040714, -0.224802, 0.106557, 0.311273, 0.058827, -0.065817 };
        var coefficients = model.Coefficients;
        Assert.NotNull(coefficients);
        for (int j = 0; j < expected.Length; j++)
        {
            Assert.Equal(expected[j], coefficients is null ? double.NaN : coefficients[j], 4);
        }

        // Median survival of row 0: exp(eta) * ln(2)^sigma = 86.91 weeks.
        var median = model.Predict(Rows(x, 1));
        Assert.Equal(86.9102, median[0], 2);
    }

    [Fact(Timeout = 300000)]
    public async Task DeepHit_SubjectsCensoredInTheLastBin_KeepSurvivalAboveZero()
    {
        var (x, weeks, arrests) = RossiRecidivismData.Load();
        var events = new Vector<double>(arrests.Length);
        for (int i = 0; i < arrests.Length; i++) events[i] = arrests[i];

        var model = new DeepHit<double>(new DeepHitOptions<double> { Seed = 42 });
        await model.TrainAsync(x, weeks, events);
        var survival = model.PredictSurvival(x, new Vector<double>(new[] { 52.0 }));

        // 318 of 432 subjects are censored at week 52, the end of follow-up, so the Kaplan-Meier estimate there is
        // 318 / 432 = 0.736. Without the "event-free past the last bin" cell the PMF summed to one over the bins
        // and every subject's S(52) was about 1e-11.
        double mean = 0.0;
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.True(survival[i, 0] > 0.05, $"S(52) of row {i} is {survival[i, 0]:G6}.");
            mean += survival[i, 0];
        }

        mean /= x.Rows;
        Assert.InRange(mean, 0.55, 0.9);
    }

    private static Matrix<double> Rows(Matrix<double> x, int count)
    {
        var head = new Matrix<double>(count, x.Columns);
        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j < x.Columns; j++) head[i, j] = x[i, j];
        }

        return head;
    }
}
