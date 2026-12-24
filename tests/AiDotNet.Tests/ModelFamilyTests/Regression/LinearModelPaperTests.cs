using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Multiple regression against scikit-learn, see <see cref="LinearModelReferenceTests"/>.
/// </summary>
public class MultipleRegressionPaperTests
{
    [Fact]
    public void Fit_MatchesScikitLearn() => LinearModelReferenceTests.CheckFits("linear");

    [Fact]
    public void WeightedFit_MatchesScikitLearn() => LinearModelReferenceTests.CheckWeightedFits("linear");
}

/// <summary>
/// Ridge regression against scikit-learn, see <see cref="LinearModelReferenceTests"/>.
/// </summary>
public class RidgeRegressionPaperTests
{
    [Fact]
    public void Fit_MatchesScikitLearn() => LinearModelReferenceTests.CheckFits("ridge");

    [Fact]
    public void WeightedFit_MatchesScikitLearn() => LinearModelReferenceTests.CheckWeightedFits("ridge");
}

/// <summary>
/// Lasso regression against scikit-learn, see <see cref="LinearModelReferenceTests"/>.
/// </summary>
public class LassoRegressionPaperTests
{
    [Fact]
    public void Fit_MatchesScikitLearn() => LinearModelReferenceTests.CheckFits("lasso");

    [Fact]
    public void WeightedFit_MatchesScikitLearn() => LinearModelReferenceTests.CheckWeightedFits("lasso");
}

/// <summary>
/// ElasticNet regression against scikit-learn, see <see cref="LinearModelReferenceTests"/>.
/// </summary>
public class ElasticNetRegressionPaperTests
{
    [Fact]
    public void Fit_MatchesScikitLearn() => LinearModelReferenceTests.CheckFits("elasticNet");

    [Fact]
    public void WeightedFit_MatchesScikitLearn() => LinearModelReferenceTests.CheckWeightedFits("elasticNet");
}
