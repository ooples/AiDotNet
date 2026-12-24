using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Partial least squares regression against scikit-learn's PLSRegression, see <see cref="ComponentRegressionReferences"/>.
/// </summary>
public class PartialLeastSquaresRegressionPaperTests
{
    [Fact]
    public void Fit_MatchesScikitLearn_WithEverySetting() => ComponentRegressionReferences.CheckAll("pls", weighted: false);

    [Fact]
    public void WholeNumberWeights_AreRepeatedRows() => ComponentRegressionReferences.CheckAll("pls", weighted: true);

    [Fact]
    public void SavedAndClonedModels_PredictTheSame_AndACloneRetrainsTheSame()
        => ComponentRegressionReferences.CheckSavedClonedAndRetrained("pls");

    [Fact]
    public void SinglePrecision_MatchesTheDoubleReference() => ComponentRegressionReferences.CheckSinglePrecision("pls");

    [Fact]
    public void ConstantTarget_IsPredictedEverywhere()
    {
        var (x, _) = ComponentRegressionReferences.Data("mixed");
        var y = new Vector<double>(x.Rows);
        for (int i = 0; i < y.Length; i++) y[i] = 0.1;
        var model = new PartialLeastSquaresRegression<double>();
        model.Train(x, y);
        Assert.All(model.Predict(x).ToArray(), v => Assert.Equal(0.1, v, 12));
    }

    [Fact]
    public void InvalidSettings_AreRejected()
    {
        var (x, y) = ComponentRegressionReferences.Data("mixed");
        Assert.Throws<InvalidOperationException>(() => new PartialLeastSquaresRegression<double>(
            new PartialLeastSquaresRegressionOptions<double> { NumComponents = 0 }).Train(x, y));
    }
}
