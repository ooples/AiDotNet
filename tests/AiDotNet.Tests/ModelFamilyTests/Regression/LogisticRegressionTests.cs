using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class LogisticRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LogisticRegression<double>();

    /// <summary>
    /// Logistic regression classifies, so it is trained on class labels, here four ordered bins of the harness's
    /// continuous target, which keeps the label monotone in that target.
    /// </summary>
    protected override Vector<double> ToTarget(Vector<double> y) => ToT(BinIntoClasses(y, 4));

    /// <summary>
    /// Predictions are class labels, so shifting or scaling the target, mean-zero residuals and R-squared against the
    /// continuous response say nothing about this model.
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    // Three features, 200 rows, a linear rule with an intercept and every seventh label flipped, so the classes
    // overlap and the unpenalized maximum-likelihood fit is finite.
    private static (Matrix<double> X, Vector<double> Y) OverlappingClasses()
    {
        const int n = 200, p = 3;
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = Math.Sin(0.37 * (i + 1) * (j + 1)) * (j + 1) + 0.1 * j;
            double z = 2.0 * x[i, 0] - 1.0 * x[i, 1] + 0.5 * x[i, 2] + 0.3;
            y[i] = z > 0 ? 1.0 : 0.0;
            if (i % 7 == 0) y[i] = 1.0 - y[i];
        }

        return (x, y);
    }

    [Fact]
    public void Train_MatchesScikitLearnUnpenalizedFit()
    {
        // The maximum-likelihood fit is unique, so any solver must reach it. These are its values from Newton's method in
        // 40-digit arithmetic on the same rows. scikit-learn 1.9.1, LogisticRegression(C=np.inf, tol=1e-12,
        // max_iter=100000), stops within 1e-8 of them (coef [1.6043156922792248, -0.4229598633027594,
        // 0.4277209006713329], intercept 0.6320495715983193), too far away to be compared at eight decimals itself.
        var (x, y) = OverlappingClasses();
        var model = new LogisticRegression<double>(new LogisticRegressionOptions<double> { Alpha = 0.0, Tolerance = 1e-10 });

        model.Train(x, y);

        Assert.Equal(1.6043156840581481, model.Coefficients[0], 8);
        Assert.Equal(-0.4229598614087358, model.Coefficients[1], 8);
        Assert.Equal(0.4277208977848304, model.Coefficients[2], 8);
        Assert.Equal(0.6320495708956673, model.Intercept, 8);
    }

    [Fact]
    public void Train_GradientDescentSolverReachesTheSameRegularizedMinimum()
    {
        // Both solvers minimize one objective, so they must reach the same penalized minimum.
        var (x, y) = OverlappingClasses();
        LogisticRegression<double> Fit(bool gradientDescent)
        {
            var options = new LogisticRegressionOptions<double> { Alpha = 20.0, Tolerance = 1e-9, MaxIterations = 200_000, LearningRate = 1.0 };
            var model = new LogisticRegression<double>(options);
            if (gradientDescent) options.Solver = model.CreateGradientDescentSolver();
            model.Train(x, y);
            return model;
        }

        var builtIn = Fit(gradientDescent: false);
        var descent = Fit(gradientDescent: true);
        var unpenalized = new LogisticRegression<double>(new LogisticRegressionOptions<double> { Alpha = 0.0, Tolerance = 1e-10 });
        unpenalized.Train(x, y);

        for (int j = 0; j < 3; j++)
            Assert.Equal(descent.Coefficients[j], builtIn.Coefficients[j], 4);
        Assert.Equal(descent.Intercept, builtIn.Intercept, 4);

        double Norm(Vector<double> v) => Math.Sqrt(v.DotProduct(v));
        Assert.True(Norm(builtIn.Coefficients) < Norm(unpenalized.Coefficients),
            $"L2 should shrink the coefficients: penalized norm {Norm(builtIn.Coefficients)}, unpenalized {Norm(unpenalized.Coefficients)}.");
    }

    protected override string? Reference => "statsmodels.MNLogit(bins [100, 200]) [labels]";

    private const string BinaryReference = "statsmodels.Logit(y > 140) [probabilities]";

    protected override IEnumerable<string> AdditionalReferences =>
        new[] { 0, 1, 2 }.Select(c => $"statsmodels.MNLogit(bins [100, 200]) [P(class {c})]").Append(BinaryReference);

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new LogisticRegression<double>(new LogisticRegressionOptions<double> { Alpha = 0.0, Tolerance = 1e-12, MaxIterations = 1000 });

    [Theory]
    [InlineData(BinaryReference, 1)]
    [InlineData("statsmodels.MNLogit(bins [100, 200]) [P(class 0)]", 0)]
    [InlineData("statsmodels.MNLogit(bins [100, 200]) [P(class 1)]", 1)]
    [InlineData("statsmodels.MNLogit(bins [100, 200]) [P(class 2)]", 2)]
    public void ReferenceImplementation_ReproducesHeldOutClassProbabilities(string name, int classIndex)
    {
        var reference = RegressionReferenceFixtures.Get(name);
        var data = reference.LoadData();
        var model = (LogisticRegression<double>)CreateReferenceModel(reference, data.TrainX.Columns);
        model.Train(data.TrainX, data.TrainY);
        reference.AssertMatches(model.PredictProbabilities(data.TestX).GetColumn(classIndex), data.TestY);
    }
}
