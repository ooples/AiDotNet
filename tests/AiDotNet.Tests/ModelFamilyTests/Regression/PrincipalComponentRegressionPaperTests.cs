using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Principal component regression against scikit-learn's StandardScaler, PCA and LinearRegression, see <see cref="ComponentRegressionReferences"/>.
/// </summary>
public class PrincipalComponentRegressionPaperTests
{
    [Fact]
    public void Fit_MatchesScikitLearn_WithEverySetting() => ComponentRegressionReferences.CheckAll("pcr", weighted: false);

    [Fact]
    public void WholeNumberWeights_AreRepeatedRows() => ComponentRegressionReferences.CheckAll("pcr", weighted: true);

    [Fact]
    public void SavedAndClonedModels_PredictTheSame_AndACloneRetrainsTheSame()
        => ComponentRegressionReferences.CheckSavedClonedAndRetrained("pcr");

    [Fact]
    public void SinglePrecision_MatchesTheDoubleReference() => ComponentRegressionReferences.CheckSinglePrecision("pcr");

    [Fact]
    public void ConstantTarget_IsPredictedEverywhere()
    {
        var (x, _) = ComponentRegressionReferences.Data("mixed");
        var y = new Vector<double>(x.Rows);
        for (int i = 0; i < y.Length; i++) y[i] = 0.1;
        var model = new PrincipalComponentRegression<double>();
        model.Train(x, y);
        Assert.All(model.Predict(x).ToArray(), v => Assert.Equal(0.1, v, 12));
    }

    [Fact]
    public void InvalidSettings_AreRejected()
    {
        var (x, y) = ComponentRegressionReferences.Data("mixed");
        Assert.Throws<InvalidOperationException>(() => new PrincipalComponentRegression<double>(
            new PrincipalComponentRegressionOptions<double> { NumComponents = -1 }).Train(x, y));
        Assert.Throws<InvalidOperationException>(() => new PrincipalComponentRegression<double>(
            new PrincipalComponentRegressionOptions<double> { ExplainedVarianceRatio = 1.5 }).Train(x, y));
    }
}
