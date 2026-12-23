using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// The shared sample-weight and class-weight rules, against scikit-learn's compute_class_weight
/// (scripts/reference-fixtures/class_weights.py).
/// </summary>
public class TrainingWeightsTests
{
    private static JsonElement Reference()
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Classification/ReferenceData/class_weights.json")));
        return document.RootElement.Clone();
    }

    private static double[] Values(JsonElement reference, string name)
        => reference.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static DomainAdaptationClassifierOptions<double> Options(
        ClassWeightMode mode, Dictionary<double, double>? weights = null)
        => new() { ClassWeightMode = mode, ClassWeights = weights };

    [Theory]
    [InlineData("balanced")]
    [InlineData("balancedBySampleWeight")]
    [InlineData("custom")]
    public void ClassWeights_MatchScikitLearn(string name)
    {
        var reference = Reference();
        double[] classes = Values(reference, "classes");
        int[] classOfRow = Values(reference, "labels").Select(l => Array.IndexOf(classes, l)).ToArray();
        var options = name == "custom"
            ? Options(ClassWeightMode.Custom, new Dictionary<double, double> { [5.0] = 2.5, [9.0] = 0.75 })
            : Options(ClassWeightMode.Balanced);
        double[]? counting = name == "balancedBySampleWeight" ? Values(reference, "sampleWeights") : null;

        double[] actual = TrainingWeights.ForClasses(options, classes, classOfRow, counting);

        double[] expected = Values(reference, name);
        Assert.Equal(expected.Length, actual.Length);
        for (int c = 0; c < expected.Length; c++) Assert.Equal(expected[c], actual[c], 14);
    }

    [Fact]
    public void RowWeights_AreTheProductOfSampleAndClassWeights()
    {
        double[]? rows = TrainingWeights.ForRows(new[] { 0.5, 2.0, 3.0 }, new[] { 2.0, 10.0 }, new[] { 0, 1, 0 }, false);

        Assert.Equal(new[] { 1.0, 20.0, 6.0 }, rows);
        Assert.Null(TrainingWeights.ForRows(null, new[] { 1.0, 1.0 }, new[] { 0, 1, 0 }, false));
    }

    [Fact]
    public void ClassWeightOptions_ThatContradictEachOther_AreRejected()
    {
        var weights = new Dictionary<double, double> { [1.0] = 2.0 };
        Assert.Throws<InvalidOperationException>(() => Options(ClassWeightMode.Custom).Validate());
        Assert.Throws<InvalidOperationException>(() => Options(ClassWeightMode.None, weights).Validate());
        Assert.Throws<InvalidOperationException>(() => Options(ClassWeightMode.Balanced, weights).Validate());
        Assert.Throws<InvalidOperationException>(() => Options(
            ClassWeightMode.Custom, new Dictionary<double, double> { [1.0] = double.NaN }).Validate());
        Options(ClassWeightMode.Custom, weights).Validate();
    }

    [Fact]
    public void SampleWeights_ThatCannotBeUsed_AreRejected()
    {
        static double[] Check(bool allowNegative, params double[] values)
            => TrainingWeights.Validate(new Vector<double>(values), 2, allowNegative);

        Assert.Throws<ArgumentException>(() => Check(true, 1.0));
        Assert.Throws<ArgumentException>(() => Check(true, 1.0, double.NaN));
        Assert.Throws<ArgumentException>(() => Check(true, 1.0, double.PositiveInfinity));
        Assert.Throws<ArgumentException>(() => Check(true, 0.0, 0.0));
        Assert.Throws<ArgumentException>(() => Check(false, 1.0, -0.5));
        Assert.Equal(new[] { 1.0, -0.5 }, Check(true, 1.0, -0.5));
        Assert.Equal(new[] { 0.0, 1.0 }, Check(false, 0.0, 1.0));
    }

    [Fact]
    public void Training_WithWeightsAModelCannotUse_NamesTheModel()
    {
        // scikit-learn's KNeighborsRegressor has no sample weights either.
        ISampleWeightedModel<double, Matrix<double>, Vector<double>> model = new KNearestNeighborsRegression<double>();
        var x = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 } });
        var y = new Vector<double>(new[] { 1.0, 2.0 });

        Assert.False(model.SupportsSampleWeights);
        var error = Assert.Throws<NotSupportedException>(() => model.Train(x, y, new Vector<double>(new[] { 1.0, 2.0 })));
        Assert.StartsWith("KNearestNeighborsRegression does not support sample weights.", error.Message);
    }
}
