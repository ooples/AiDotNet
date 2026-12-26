using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// The penalties of <see cref="BetaRegression{T}"/> and <see cref="ZeroInflatedRegression{T}"/> against the minimum of the
/// penalized negative log-likelihood. The answers come from
/// scripts/reference-fixtures/statistical_regression_penalties.py.
/// </summary>
public class StatisticalRegressionPenaltyTests
{
    [Fact]
    public void Nearly_collinear_coordinate_descent_reports_nonconvergence()
    {
        var gram = new Matrix<double>(3, 3);
        gram[0, 0] = 4;
        gram[1, 1] = gram[2, 2] = 1;
        gram[1, 2] = gram[2, 1] = 0.999999;
        var moments = new Vector<double>(new[] { 0.0, 2, 2 });
        var error = Assert.Throws<InvalidOperationException>(() =>
            PenalizedNormalEquations.Solve(gram, moments, 1, 0, (_, _) => throw new InvalidOperationException("Unexpected fallback")));
        Assert.Contains("did not converge", error.Message);
    }

    private const int Rows = 80;

    /// <summary>L1 and L2 of the mean, L1 and L2 of the precision, then both intercepts with their coefficients.</summary>
    public static TheoryData<double, double, double, double, double[]> BetaCases() => new()
    {
        { 0.0, 0.01, 0.0, 0.01, new[] { 0.3080868523089704, 0.8071864176411311, -0.47711024898885296, 0.053391950936893105, 3.2054322105109643, 0.20058893526825597, -0.10238937724168144, -1.0003113540155015 } },
        { 0.0, 0.0, 0.0, 0.0, new[] { 0.30808878289481284, 0.8074782354811034, -0.47730509494131346, 0.05340525740148859, 3.205493171787451, 0.2007485458643699, -0.10271148092555768, -1.0005146257017443 } },
        { 2.0, 0.0, 0.0, 0.0, new[] { 0.28432433488635495, 0.7333617296768828, -0.4028193657850586, 0.0, 3.1543647984440093, 0.1221209710773284, -0.02050655473949404, -1.0062424044246578 } },
        { 0.0, 5.0, 0.0, 0.0, new[] { 0.30376320995261835, 0.6829054524541113, -0.3988395405025278, 0.04805179592911923, 3.135022277891395, 0.16250667525879905, 0.01220703652544515, -1.0010726436947437 } },
        { 0.0, 0.0, 2.0, 0.0, new[] { 0.30507757720679696, 0.8071530373811732, -0.4719625530222276, 0.04895713972690349, 3.199947307308907, 0.11088341671243526, -0.024629090156014173, -0.9278678468597369 } },
        { 0.0, 0.0, 0.0, 5.0, new[] { 0.3070170374260553, 0.8116595316496904, -0.4755688891906862, 0.05181174195128012, 3.1986102256450932, 0.15478721835564416, -0.08035569517218777, -0.861887234248886 } },
        { 1.0, 2.0, 0.5, 3.0, new[] { 0.2914373946282115, 0.7212167131229641, -0.40596512895246817, 0.01854373897102063, 3.1500398288548177, 0.10137820285620165, 0.0, -0.8998355714874504 } },
        { 1000.0, 0.0, 1000.0, 0.0, new[] { 0.27986338190509547, 0.0, 0.0, 0.0, 2.02203581542449, 0.0, 0.0, 0.0 } },
    };

    /// <summary>L1 and L2 of the count, L1 and L2 of the zero inflation, then both intercepts with their coefficients.</summary>
    public static TheoryData<double, double, double, double, double[]> ZeroInflatedCases() => new()
    {
        { 0.0, 0.01, 0.0, 0.01, new[] { 0.742051669077308, 0.3973820989110335, -0.45089024405533584, 0.26734679083992013, -0.7058859464261624, -0.2095334631670282, -0.09362540815399467, -0.18099024319347004 } },
        { 0.0, 0.0, 0.0, 0.0, new[] { 0.741990098878722, 0.39740383239925786, -0.4510763972395722, 0.26742699095174005, -0.7059901465255181, -0.20998203810302635, -0.09399827891904014, -0.18117670219360527 } },
        { 2.0, 0.0, 0.0, 0.0, new[] { 0.779536177956731, 0.35767204665098534, -0.3772635090318282, 0.20285935964782373, -0.6533131922329553, -0.22687154405823282, -0.004088728514026195, -0.2570689657755251 } },
        { 0.0, 5.0, 0.0, 0.0, new[] { 0.7731968655397466, 0.3595644486108857, -0.38599977419323345, 0.2266293099790016, -0.6619567107766766, -0.2280954528545897, -0.019747043412200575, -0.23467741648258605 } },
        { 0.0, 0.0, 2.0, 0.0, new[] { 0.73112916495647, 0.424866963128136, -0.4386747570810857, 0.280760868730568, -0.7297577156477352, 0.0, 0.0, 0.0 } },
        { 0.0, 0.0, 0.0, 5.0, new[] { 0.737322175966082, 0.41163748238774456, -0.4443664215618151, 0.27317567412169463, -0.7137011254373189, -0.09678209968145898, -0.0488604067375415, -0.0940778842702237 } },
        { 1.0, 2.0, 0.5, 3.0, new[] { 0.7642943984814949, 0.37880551026460346, -0.3864858103823312, 0.23222150025021465, -0.6801147959764149, -0.07018914867235684, 0.0, -0.09195438560473662 } },
        { 1000.0, 0.0, 1000.0, 0.0, new[] { 0.9029795838986128, 0.0, 0.0, 0.0, -0.5249652980478485, 0.0, 0.0, 0.0 } },
    };

    private static double Feature(int row, int column) => column switch
    {
        0 => row * 7 % 11 / 5.0 - 1,
        1 => row * 5 % 13 / 6.0 - 1,
        _ => row * 3 % 7 / 3.0 - 1,
    };

    private static double Rate(int row)
        => 1 / (1 + Math.Exp(-(0.3 + 0.8 * Feature(row, 0) - 0.5 * Feature(row, 1)
            + 1.5 * (row * 17 % 19 / 18.0 - 0.5) * (1 + 0.5 * Feature(row, 2)))));

    private static double Count(int row)
        => row * 11 % 5 < 2 ? 0 : Math.Floor(Math.Exp(0.6 + 0.5 * Feature(row, 0) - 0.4 * Feature(row, 1)) + row * 13 % 7 / 3.0);

    private static Matrix<T> Features<T>(Func<double, T> convert)
        => Matrix<T>.FromRows(Enumerable.Range(0, Rows)
            .Select(i => new Vector<T>(Enumerable.Range(0, 3).Select(j => convert(Feature(i, j))).ToArray())).ToArray());

    private static Vector<T> Target<T>(Func<int, double> value, Func<double, T> convert)
        => new(Enumerable.Range(0, Rows).Select(i => convert(value(i))).ToArray());

    private static BetaRegressionOptions BetaOptions(double l1, double l2, double precisionL1, double precisionL2) => new()
    {
        ModelVariablePrecision = true, MaxIterations = 10000, Tolerance = 1e-13,
        L1Regularization = l1, L2Regularization = l2,
        PrecisionL1Regularization = precisionL1, PrecisionL2Regularization = precisionL2,
    };

    private static ZeroInflatedRegressionOptions CountOptions(double l1, double l2, double zeroL1, double zeroL2) => new()
    {
        MaxIterations = 100000, Tolerance = 1e-13,
        CountL1Regularization = l1, CountL2Regularization = l2,
        ZeroInflationL1Regularization = zeroL1, ZeroInflationL2Regularization = zeroL2,
    };

    private static double[] Fitted<T>(BetaRegression<T> model, Func<T, double> convert)
    {
        Assert.NotNull(model.MeanCoefficients);
        Assert.NotNull(model.PrecisionCoefficients);
        // The reference uses the log-link intercept. Precision exposes its value on the response scale.
        return new[] { model.MeanIntercept }.Concat(model.MeanCoefficients.ToArray()).Select(convert)
            .Append(Math.Log(convert(model.Precision))).Concat(model.PrecisionCoefficients.ToArray().Select(convert)).ToArray();
    }

    // The model does not expose its intercepts; the predictions for a row of zeros give both.
    private static double[] Fitted<T>(ZeroInflatedRegression<T> model, Func<T, double> convert)
    {
        var origin = new Matrix<T>(1, 3);
        double rate = convert(model.PredictConditionalCountAsync(origin).GetAwaiter().GetResult()[0]);
        double zero = convert(model.PredictZeroProbabilityAsync(origin).GetAwaiter().GetResult()[0]);
        Assert.NotNull(model.CountCoefficients);
        Assert.NotNull(model.ZeroCoefficients);
        return new[] { Math.Log(rate) }.Concat(model.CountCoefficients.ToArray().Select(convert))
            .Append(Math.Log(zero / (1 - zero))).Concat(model.ZeroCoefficients.ToArray().Select(convert)).ToArray();
    }

    private static void Check(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] == 0) Assert.Equal(0, actual[i]);
            else Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
        }
    }

    [Theory]
    [MemberData(nameof(BetaCases))]
    public void Beta_penalties_reach_the_penalized_optimum(
        double l1, double l2, double precisionL1, double precisionL2, double[] expected)
    {
        var model = new BetaRegression<double>(BetaOptions(l1, l2, precisionL1, precisionL2));
        model.Train(Features(v => v), Target(Rate, v => v));
        Check(expected, Fitted(model, v => v), 1e-6);

        var single = new BetaRegression<float>(BetaOptions(l1, l2, precisionL1, precisionL2));
        single.Train(Features(v => (float)v), Target(Rate, v => (float)v));
        // The fit stops when the likelihood no longer changes in float. One such step (8e-6 here) leaves a precision
        // coefficient open by about 1e-3.
        Check(expected, Fitted(single, v => v), 2e-3);
    }

    [Theory]
    [MemberData(nameof(ZeroInflatedCases))]
    public void Zero_inflated_penalties_reach_the_penalized_optimum(
        double l1, double l2, double zeroL1, double zeroL2, double[] expected)
    {
        var model = new ZeroInflatedRegression<double>(CountOptions(l1, l2, zeroL1, zeroL2));
        model.Train(Features(v => v), Target(Count, v => v));
        Check(expected, Fitted(model, v => v), 1e-5);

        var single = new ZeroInflatedRegression<float>(CountOptions(l1, l2, zeroL1, zeroL2));
        single.Train(Features(v => (float)v), Target(Count, v => (float)v));
        Check(expected, Fitted(single, v => v), 1e-2);
    }

    [Fact]
    public void Defaults_leave_beta_and_zero_inflated_models_unpenalized()
    {
        var beta = new BetaRegressionOptions();
        Assert.Equal(new[] { 0.0, 0.0, 0.0, 0.0 }, new[]
            { beta.L1Regularization, beta.L2Regularization, beta.PrecisionL1Regularization, beta.PrecisionL2Regularization });
        var count = new ZeroInflatedRegressionOptions();
        // Maximum likelihood, as statsmodels' ZeroInflatedPoisson.fit.
        Assert.Equal(new[] { 0.0, 0.0, 0.0, 0.0 }, new[]
        {
            count.CountL1Regularization, count.CountL2Regularization,
            count.ZeroInflationL1Regularization, count.ZeroInflationL2Regularization,
        });
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Unusable_strengths_are_refused(double strength)
    {
        var x = Features(v => v);
        for (int position = 0; position < 4; position++)
        {
            var s = Enumerable.Range(0, 4).Select(i => i == position ? strength : 0).ToArray();
            Assert.Throws<ArgumentOutOfRangeException>(
                () => new BetaRegression<double>(BetaOptions(s[0], s[1], s[2], s[3])).Train(x, Target(Rate, v => v)));
            Assert.Throws<ArgumentOutOfRangeException>(
                () => new ZeroInflatedRegression<double>(CountOptions(s[0], s[1], s[2], s[3])).Train(x, Target(Count, v => v)));
        }
    }

    [Fact]
    public void Clone_and_load_keep_the_fit_and_a_retrained_clone_keeps_the_penalties()
    {
        var x = Features(v => v);
        var beta = new BetaRegression<double>(BetaOptions(1, 2, 0.5, 3));
        beta.Train(x, Target(Rate, v => v));
        var betaClone = (BetaRegression<double>)beta.Clone();
        Assert.Equal(beta.Predict(x).ToArray(), betaClone.Predict(x).ToArray());
        betaClone.Train(x, Target(Rate, v => v));
        Assert.Equal(Fitted(beta, v => v), Fitted(betaClone, v => v));
        var betaLoaded = new BetaRegression<double>();
        betaLoaded.Deserialize(beta.Serialize());
        Assert.Equal(beta.Predict(x).ToArray(), betaLoaded.Predict(x).ToArray());

        var count = new ZeroInflatedRegression<double>(CountOptions(1, 2, 0.5, 3));
        count.Train(x, Target(Count, v => v));
        var countClone = (ZeroInflatedRegression<double>)count.Clone();
        Assert.Equal(count.Predict(x).ToArray(), countClone.Predict(x).ToArray());
        countClone.Train(x, Target(Count, v => v));
        Assert.Equal(Fitted(count, v => v), Fitted(countClone, v => v));
        var countLoaded = new ZeroInflatedRegression<double>();
        countLoaded.Deserialize(count.Serialize());
        Assert.Equal(count.Predict(x).ToArray(), countLoaded.Predict(x).ToArray());
    }
}
