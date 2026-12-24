using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Poisson regression against the fits of the official libraries, see <see cref="GeneralizedLinearModelReferenceTests"/>.
/// </summary>
public class PoissonRegressionPaperTests
{
    [Fact]
    public void Fits_MatchTheOfficialLibraries() => GeneralizedLinearModelReferenceTests.CheckFits("Poisson", 16);

    [Fact]
    public void SinglePrecisionAndDefaultTolerance_MatchToo()
        => GeneralizedLinearModelReferenceTests.CheckSinglePrecision("Poisson");
}

/// <summary>
/// Gamma regression against the fits of the official libraries, see <see cref="GeneralizedLinearModelReferenceTests"/>.
/// </summary>
public class GammaRegressionPaperTests
{
    [Fact]
    public void Fits_MatchTheOfficialLibraries() => GeneralizedLinearModelReferenceTests.CheckFits("Gamma", 20);

    [Fact]
    public void SinglePrecisionAndDefaultTolerance_MatchToo()
        => GeneralizedLinearModelReferenceTests.CheckSinglePrecision("Gamma");
}

/// <summary>
/// InverseGaussian regression against the fits of the official libraries, see <see cref="GeneralizedLinearModelReferenceTests"/>.
/// </summary>
public class InverseGaussianRegressionPaperTests
{
    [Fact]
    public void Fits_MatchTheOfficialLibraries() => GeneralizedLinearModelReferenceTests.CheckFits("InverseGaussian", 24);

    [Fact]
    public void SinglePrecisionAndDefaultTolerance_MatchToo()
        => GeneralizedLinearModelReferenceTests.CheckSinglePrecision("InverseGaussian");
}

/// <summary>
/// Tweedie regression against the fits of the official libraries, see <see cref="GeneralizedLinearModelReferenceTests"/>.
/// </summary>
public class TweedieRegressionPaperTests
{
    [Fact]
    public void Fits_MatchTheOfficialLibraries() => GeneralizedLinearModelReferenceTests.CheckFits("Tweedie", 40);

    [Fact]
    public void SinglePrecisionAndDefaultTolerance_MatchToo()
        => GeneralizedLinearModelReferenceTests.CheckSinglePrecision("Tweedie");
}

/// <summary>
/// NegativeBinomial regression against the fits of the official libraries, see <see cref="GeneralizedLinearModelReferenceTests"/>.
/// </summary>
public class NegativeBinomialRegressionPaperTests
{
    [Fact]
    public void Fits_MatchTheOfficialLibraries() => GeneralizedLinearModelReferenceTests.CheckFits("NegativeBinomial", 12);

    [Fact]
    public void SinglePrecisionAndDefaultTolerance_MatchToo()
        => GeneralizedLinearModelReferenceTests.CheckSinglePrecision("NegativeBinomial");
}
