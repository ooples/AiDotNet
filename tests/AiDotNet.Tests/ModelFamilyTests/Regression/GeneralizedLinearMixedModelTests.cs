using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression.MixedEffects;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class GeneralizedLinearMixedModelTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
    {
        // GLMM defaults to a BINOMIAL family with a logit link, which models a probability in
        // (0, 1). This base class exercises continuous-response invariants — recovering a constant
        // target of 7.5, positive R-squared on linear data, coefficient signs — none of which a
        // bounded probability can satisfy: the inverse logit saturates at 1.0 and R-squared goes
        // sharply negative against targets outside the unit interval. Those failures measured the
        // mismatch, not the model.
        //
        // A Gaussian family with an identity link is the GLMM special case that IS a continuous
        // regression (and reduces to a linear mixed model), so it is the configuration these
        // invariants actually apply to. Binomial behaviour belongs in classification tests.
        var options = new GLMMOptions<double>
        {
            Family = GLMMFamily.Gaussian,
            LinkFunction = GLMMLinkFunction.Identity,
        };

        var model = new GeneralizedLinearMixedModel<double>(options);

        // GLMM requires at least one random effect. Use a random intercept
        // grouped by the first feature column (column 0 treated as group indicator).
        model.AddRandomIntercept("group", groupColumnIndex: 0);
        return model;
    }

    /// <summary>
    /// A mixed model needs a grouping column, and this harness only generates continuous features,
    /// so column 0 is used as the group indicator. With continuous values every observation lands
    /// in its own group of one: the random intercepts then fit each residual exactly, leaving the
    /// fixed effects nothing to explain and held-out R-squared strongly negative. That measures the
    /// degenerate grouping the harness forces, not the estimator — the invariants pass for this
    /// model whenever it is given a genuine grouping variable with repeated levels.
    /// </summary>
    protected override bool PredictiveQualityInvariantsApplicable => false;

    /// <summary>
    /// Column 0 is the grouping column, so it is a factor rather than a predictor and has no fixed
    /// effect of its own - the same convention lme4 uses for <c>y ~ x + (1|group)</c>.
    /// </summary>
    protected override ISet<int> StructuralFeatureIndices => new HashSet<int> { 0 };

    [ScaledFact(120000)]
    public async Task TrainedClone_PreservesAndOwnsCompleteFittedState()
    {
        await Task.Yield();

        var model = (GeneralizedLinearMixedModel<double>)CreateModel();
        var (x, y) = ModelTestHelpers.GenerateLinearData(40, 3, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42), noise: 0.05);
        model.Train(x, y);

        var clone = (GeneralizedLinearMixedModel<double>)model.Clone();
        var expected = model.Predict(x);
        var actual = clone.Predict(x);

        Assert.Equal(model.Dispersion, clone.Dispersion, 12);
        Assert.Equal(model.LogLikelihood, clone.LogLikelihood, 12);
        Assert.Equal(model.AIC, clone.AIC, 12);
        Assert.Equal(model.BIC, clone.BIC, 12);
        Assert.Equal(model.FixedEffects.ToArray(), clone.FixedEffects.ToArray());
        Assert.Equal(model.VarianceComponents.TotalVariance, clone.VarianceComponents.TotalVariance, 12);
        Assert.Equal(expected.ToArray(), actual.ToArray());

        double originalFirstEffect = model.FixedEffects[0];
        clone.FixedEffects[0] += 1.0;
        Assert.Equal(originalFirstEffect, model.FixedEffects[0]);

        Assert.Equal(model.RandomEffects.Count, clone.RandomEffects.Count);
        for (int i = 0; i < model.RandomEffects.Count; i++)
        {
            var sourceEffect = model.RandomEffects[i];
            var clonedEffect = clone.RandomEffects[i];
            Assert.NotSame(sourceEffect, clonedEffect);
            Assert.NotSame(sourceEffect.CovarianceMatrix, clonedEffect.CovarianceMatrix);
            Assert.Equal(sourceEffect.NumberOfGroups, clonedEffect.NumberOfGroups);

            Assert.NotNull(sourceEffect.GroupCoefficients);
            Assert.NotNull(clonedEffect.GroupCoefficients);
            Assert.NotSame(sourceEffect.GroupCoefficients, clonedEffect.GroupCoefficients);
            Assert.Equal(
                sourceEffect.GroupCoefficients.Keys.OrderBy(key => key),
                clonedEffect.GroupCoefficients.Keys.OrderBy(key => key));

            foreach (double groupId in sourceEffect.GroupCoefficients.Keys)
            {
                Vector<double> sourceBlup = sourceEffect.GroupCoefficients[groupId];
                Vector<double> clonedBlup = clonedEffect.GroupCoefficients[groupId];
                Assert.NotSame(sourceBlup, clonedBlup);
                Assert.Equal(sourceBlup.ToArray(), clonedBlup.ToArray());
            }
        }
    }

    protected override string? Reference =>
        "statsmodels.MixedLM(groups=firm, reml=False) fixed part + BLUP [GLMM Gaussian/identity, PQL]";

    /// <summary>
    /// Gaussian family, identity link, PQL: one maximum-likelihood linear mixed fit with a random intercept per firm.
    /// </summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
    {
        var model = new GeneralizedLinearMixedModel<double>(new GLMMOptions<double>
        {
            Family = GLMMFamily.Gaussian,
            LinkFunction = GLMMLinkFunction.Identity,
            EstimationMethod = GLMMEstimationMethod.PQL,
            MaxIterations = 100000,
            Tolerance = 1e-12,
            NegBinomialTheta = 1.0
        });
        model.AddRandomIntercept("firm", groupColumnIndex: 0);
        return model;
    }

    /// <summary>
    /// For the Gaussian family with the identity link the Laplace approximation is exact, so the Laplace fit is the
    /// maximum-likelihood linear mixed model: the same statsmodels reference as PQL.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Laplace_Gaussian_IsMaximumLikelihood()
    {
        await Task.Yield();
        var reference = RegressionReferenceFixtures.Get(Reference!);
        var data = reference.LoadData();
        var model = new GeneralizedLinearMixedModel<double>(new GLMMOptions<double>
        {
            Family = GLMMFamily.Gaussian,
            LinkFunction = GLMMLinkFunction.Identity,
            EstimationMethod = GLMMEstimationMethod.Laplace,
            MaxIterations = 100000,
            Tolerance = 1e-12,
            NegBinomialTheta = 1.0
        });
        model.AddRandomIntercept("firm", groupColumnIndex: 0);
        model.Train(data.TrainX, data.TrainY);
        reference.AssertMatches(model.Predict(data.TestX), data.TestY);
    }
}

/// <summary>
/// Reference test for the Laplace estimation option on a non-Gaussian family, where it differs from PQL.
/// </summary>
public class GeneralizedLinearMixedModelLaplaceTests
{
    /// <summary>The fixture this class checks (read by the reference coverage gate).</summary>
    protected string? Reference =>
        "SciPy Laplace-approximation Poisson GLMM (random intercept per firm), exp(fixed part + conditional mode)";

    /// <summary>
    /// The Laplace option maximizes the Laplace-approximated likelihood (it used to run PQL under another name). For a
    /// Poisson random-intercept model the reference is an independent SciPy implementation of the same criterion
    /// (lme4's nAGQ = 1); no installed library fits a frequentist Laplace GLMM.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Laplace_Poisson_MatchesIndependentLaplaceFit()
    {
        await Task.Yield();
        var reference = RegressionReferenceFixtures.Get(Reference!);
        var data = reference.LoadData();
        var model = new GeneralizedLinearMixedModel<double>(new GLMMOptions<double>
        {
            Family = GLMMFamily.Poisson,
            LinkFunction = GLMMLinkFunction.Log,
            EstimationMethod = GLMMEstimationMethod.Laplace,
            MaxIterations = 2000,
            Tolerance = 1e-12,
            NegBinomialTheta = 1.0
        });
        model.AddRandomIntercept("firm", groupColumnIndex: 0);
        model.Train(data.TrainX, data.TrainY);
        reference.AssertMatches(model.Predict(data.TestX), data.TestY);
    }
}
