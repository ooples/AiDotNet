using System;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regression.MixedEffects;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// The mixed models accepted a regularizer and ignored it. Reference values from
/// <c>scripts/reference-fixtures/mixed_effects_penalties.py</c> (statsmodels 0.15, MixedLM.fit_regularized for L1).
/// </summary>
public class MixedEffectsPenaltyTests
{
    private static IRegularization<double, Matrix<double>, Vector<double>> Penalty(string kind, double strength)
    {
        var options = new RegularizationOptions { Strength = strength };
        return kind == "L1"
            ? new L1Regularization<double, Matrix<double>, Vector<double>>(options)
            : new L2Regularization<double, Matrix<double>, Vector<double>>(options);
    }

    private static (Matrix<double> X, Vector<double> Y, int[] Groups) Data()
    {
        const int n = 60, groups = 12;
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        var group = new int[n];
        for (int i = 0; i < n; i++)
        {
            int g = group[i] = ((i * i) + (i / 7)) % groups;
            x[i, 0] = Math.Sin(1.7 * i) * 2.0;
            x[i, 1] = Math.Cos((0.9 * i) + 0.4);
            double noise = Math.Sin((12.9898 * i) + 0.3) * (0.3 + (0.4 * Math.Abs(x[i, 0])));
            y[i] = 1.5 + (0.8 * x[i, 0]) - (0.5 * x[i, 1]) + (1.1 * Math.Cos((2.3 * g * g) + 0.2)) + noise;
        }

        return (x, y, group);
    }

    /// <summary>The columns x1, x2 and the group.</summary>
    private static Matrix<double> WithGroupColumn(Matrix<double> x, int[] groups)
    {
        var result = new Matrix<double>(x.Rows, 3);
        for (int i = 0; i < x.Rows; i++)
        {
            result[i, 0] = x[i, 0];
            result[i, 1] = x[i, 1];
            result[i, 2] = groups[i];
        }

        return result;
    }

    private static void Close(double[] expected, Vector<double> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("L1", 6.0, true, 1.4314884318107854, 0.6861510918553753, -0.20270942772908285, 0.6154890089367069)]
    [InlineData("L1", 30.0, true, 1.4483197887500119, 0.44754715278218593, 0.0, 0.43456643473405376)]
    [InlineData("L1", 30.0, false, 1.4483197887500119, 0.44754715278218593, 0.0, 0.43456643473405376)]
    [InlineData("L2", 25.0, true, 1.43090120726669, 0.5983584017551042, -0.22133614416403544, 0.6060790455354795)]
    [InlineData("L2", 25.0, false, 1.43090120726669, 0.5983584017551042, -0.22133614416403544, 0.6060790455354795)]
    public void MixedEffectsModel_MatchesTheReference(
        string kind, double strength, bool center, double intercept, double slope1, double slope2, double firstGroup)
    {
        var (x, y, groups) = Data();
        var model = new MixedEffectsModel<double>(
            new MixedEffectsModelOptions { CenterFeatures = center, MinObservationsPerGroup = 1, MaxIterations = 20000, Tolerance = 1e-13 },
            Penalty(kind, strength));
        model.Train(x, y, groups);

        Close(new[] { intercept, slope1, slope2 }, model.GetFixedEffects(), 1e-4);
        Close(new[] { firstGroup }, model.GetRandomEffects()[0], 1e-4);
        if (kind == "L1")
        {
            Assert.Throws<InvalidOperationException>(() => model.GetFixedEffectStandardErrors());
        }
        else
        {
            Close(new[] { 0.21539782632767593, 0.05112335491427355, 0.0635251839101112 }, model.GetFixedEffectStandardErrors(), 1e-4);
        }

        if (strength == 30.0) Assert.Equal(0.0, model.GetFixedEffects()[2]);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("L1", 0.4)]
    [InlineData("L2", 3.0)]
    public void WithoutGroups_ItIsPenalizedLeastSquares(string kind, double strength)
    {
        var (x, y, _) = Data();
        var model = new MixedEffectsModel<double>(new MixedEffectsModelOptions { MinObservationsPerGroup = 1 }, Penalty(kind, strength));
        model.Train(x, y);
        var linear = new MultipleRegression<double>(regularization: Penalty(kind, strength));
        linear.Train(x, y);

        Close(new[] { linear.Intercept, linear.Coefficients[0], linear.Coefficients[1] }, model.GetFixedEffects(), 1e-4);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("L1", 6.0, 1.4314884318107854, 0.6861510918553753, -0.20270942772908285)]
    [InlineData("L2", 25.0, 1.43090120726669, 0.5983584017551042, -0.22133614416403544)]
    public void LinearMixedModel_MatchesTheReference(string kind, double strength, double intercept, double slope1, double slope2)
    {
        var (x, y, groups) = Data();
        var model = new LinearMixedModel<double>(
            new LinearMixedModelOptions<double> { MaxIterations = 20000, Tolerance = 1e-13 }, Penalty(kind, strength));
        model.AddRandomIntercept("group", 2);
        model.Train(WithGroupColumn(x, groups), y);

        Close(new[] { intercept, slope1, slope2 }, model.FixedEffects, 1e-4);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("L1", 5.0)]
    [InlineData("L2", 5.0)]
    public void GeneralizedModel_ScoreOfEachCoefficientEqualsItsPenalty(string kind, double strength)
    {
        // Counts with a log link, where the dispersion is one: at the optimum X'(y - mu) equals the slope of the penalty,
        // and is zero for the intercept.
        const double tolerance = 1e-3;
        var (x, counts, data) = Counts();
        var model = Poisson(GLMMEstimationMethod.PQL, Penalty(kind, strength));
        model.Train(data, counts);

        var mean = model.Predict(data);
        for (int j = 0; j < 2; j++)
        {
            double beta = model.Coefficients[j];
            double score = Enumerable.Range(0, x.Rows).Sum(i => x[i, j] * (counts[i] - mean[i]));
            Assert.NotEqual(0.0, beta);
            Assert.InRange(score - (kind == "L1" ? strength * Math.Sign(beta) : strength * beta), -tolerance, tolerance);
        }

        Assert.InRange(Enumerable.Range(0, x.Rows).Sum(i => counts[i] - mean[i]), -tolerance, tolerance);
    }

    [Fact]
    [Trait("category", "unit")]
    public void GeneralizedModel_LaplaceWithL2_MatchesTheReference()
    {
        var (_, counts, data) = Counts();
        var model = Poisson(GLMMEstimationMethod.Laplace, Penalty("L2", 5.0));
        model.Train(data, counts);

        Close(new[] { 0.4318748910290907, -0.2774420653172961, 0.9275887201013165 }, model.FixedEffects, 1e-3);
    }

    private static (Matrix<double> X, Vector<double> Counts, Matrix<double> Data) Counts()
    {
        var (x, linear, groups) = Data();
        var counts = new Vector<double>(linear.Select(value => Math.Round(Math.Exp(0.6 * value))).ToArray());
        return (x, counts, WithGroupColumn(x, groups));
    }

    private static GeneralizedLinearMixedModel<double> Poisson(
        GLMMEstimationMethod method, IRegularization<double, Matrix<double>, Vector<double>> penalty)
        => new GeneralizedLinearMixedModel<double>(
            new GLMMOptions<double>
            {
                NegBinomialTheta = 1.0, Family = GLMMFamily.Poisson, LinkFunction = GLMMLinkFunction.Log,
                EstimationMethod = method, MaxIterations = 500, Tolerance = 1e-14,
            },
            penalty).AddRandomIntercept("group", 2);

    [Fact]
    [Trait("category", "unit")]
    public void GeneralizedModel_L1WithLaplace_IsRefused()
    {
        var (x, y, groups) = Data();
        var model = new GeneralizedLinearMixedModel<double>(
            new GLMMOptions<double>
            {
                NegBinomialTheta = 1.0, Family = GLMMFamily.Gaussian, LinkFunction = GLMMLinkFunction.Identity,
                EstimationMethod = GLMMEstimationMethod.Laplace,
            },
            Penalty("L1", 1.0));
        model.AddRandomIntercept("group", 2);

        Assert.Contains("PQL", Assert.Throws<NotSupportedException>(() => model.Train(WithGroupColumn(x, groups), y)).Message);
    }
}
