using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.GaussianProcesses;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.MetaLearning.Models;
using AiDotNet.Models;
using AiDotNet.Regression;
using AiDotNet.Regression.MultiOutput;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

/// <summary>
/// A model that is told which features to use either uses only those, or refuses with an error. It never ignores the call.
/// </summary>
public class FeatureSelectionContractTests
{
    // The classes that still have to follow the contract. Remove a class here when it does; never add one.
    private static readonly string[] NotYet =
    {
        "AiModelResult`3", "AutoMLModelBase`3", "CausalModelBase`1", "ClassifierBase`1", "ClusteringBase`1",
        "ExpressionTree`3", "HistGradientBoostingRegression`1", "MultiLabelClassifierBase`1", "NeuralNetworkBase`1",
        "NonLinearRegressionBase`1", "OnlineLearningModelBase`1", "RegressionBase`1", "SurvivalModelBase`1",
        "TimeSeriesModelBase`1",
    };

    // The classes that follow it: they use the selection, pass it to the model they wrap, or refuse it.
    private static readonly string[] Done =
    {
        "AutoMLEnsembleModel`1", "DefendedModel`3", "FSDPModel`3", "GaussianProcessBase`1", "LinearEmbeddingModel",
        "LinearVectorModel", "ModelBase`3", "ModelIndividual`4", "ModelWrapperBase`3", "MultiOutputRegressor`1",
        "PreprocessingFullModel", "ShardedModelBase`3", "VectorModel`1",
    };

    [Fact]
    public void EveryClassThatTakesASelection_IsListed()
    {
        var declaring = DeclaringTypes().Select(type => type.Name).Distinct().OrderBy(name => name, StringComparer.Ordinal);

        Assert.Equal(NotYet.Concat(Done).OrderBy(name => name, StringComparer.Ordinal), declaring);
    }

    [Fact]
    public void ListOfClassesStillToDo_CanOnlyShrink() => Assert.True(NotYet.Length <= 14);

    [Fact]
    public void NoFinishedClass_HasAnEmptySetActiveFeatureIndices()
    {
        var empty = DeclaringTypes()
            .Where(type => Done.Contains(type.Name))
            .Where(type => (DeclaredSetter(type)?.GetMethodBody()?.GetILAsByteArray() ?? Array.Empty<byte>())
                .All(code => code is 0x00 or 0x2A)) // nop and ret
            .Select(type => type.FullName);

        Assert.Empty(empty);
    }

    [Theory]
    [InlineData(typeof(IDiffusionModel<double>))]
    [InlineData(typeof(INoisePredictor<double>))]
    [InlineData(typeof(IVAEModel<double>))]
    [InlineData(typeof(IRLAgent<double>))]
    public void ModelsWithoutInputColumns_DoNotOfferASelection(Type model)
        => Assert.False(typeof(IFeatureAware).IsAssignableFrom(model));

    [Fact]
    public void ModelThatCannotSelect_SaysSo()
    {
        var detector = new ZScoreDetector<double>();

        var error = Assert.Throws<NotSupportedException>(() => detector.SetActiveFeatureIndices(new[] { 0 }));

        Assert.Contains("ZScoreDetector", error.Message);
    }

    public static IEnumerable<object[]> Processes() => new[] { "Standard", "MultiOutput", "MultiTask", "StudentT" }
        .Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Processes))]
    public void GaussianProcess_UsesOnlyTheSelectedColumns(string name)
    {
        var (full, cut, y) = Data();
        using var selected = Process(name);
        using var reference = Process(name);
        selected.SetActiveFeatureIndices(new[] { 3, 1 });

        selected.Fit(full, y);
        reference.Fit(cut, y);

        var expected = reference.Predict(cut).ToArray();
        Assert.All(expected, value => Assert.False(double.IsNaN(value)));
        Assert.Equal(expected, selected.Predict(full).ToArray());
        Assert.Equal(expected, selected.Predict(cut).ToArray());
        Assert.Equal(reference.Predict(cut.GetRow(2)), selected.Predict(full.GetRow(2)));
        Assert.Equal(new[] { 3, 1 }, selected.GetActiveFeatureIndices());
        Assert.True(selected.IsFeatureUsed(1));
        Assert.False(selected.IsFeatureUsed(0));
    }

    [Fact]
    public void GaussianProcess_KeepsTheSelectionThroughCopySaveAndNewKernel()
    {
        var (full, cut, y) = Data();
        using var model = Process("Standard");
        model.SetActiveFeatureIndices(new[] { 3, 1 });
        model.Fit(full, y);
        var expected = model.Predict(full).ToArray();

        using var copy = (GaussianProcessBase<double>)model.DeepCopy();
        using var loaded = Process("Standard");
        loaded.Deserialize(model.Serialize());

        foreach (var restored in new[] { copy, loaded })
        {
            Assert.Equal(new[] { 3, 1 }, restored.GetActiveFeatureIndices());
            Assert.Equal(expected, restored.Predict(full).ToArray());
            restored.Fit(full, y);
            Assert.Equal(expected, restored.Predict(full).ToArray());
        }

        var kernel = new GaussianKernel<double>(2.0);
        using var reference = new StandardGaussianProcess<double>(kernel);
        reference.Fit(cut, y);
        model.UpdateKernel(kernel);
        Assert.Equal(reference.Predict(cut).ToArray(), model.Predict(full).ToArray());
    }

    [Fact]
    public void GaussianProcess_ANewSelectionDiscardsTheFit_TheSameOneDoesNot()
    {
        var (full, cut, y) = Data(fill: 0.5);
        using var model = Process("Standard");
        model.Fit(full, y);
        var before = model.Predict(full).ToArray();

        model.SetActiveFeatureIndices(new[] { 2, 0, 1, 3 });
        Assert.Equal(before, model.Predict(full).ToArray());

        model.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Throws<InvalidOperationException>(() => model.Predict(full));
        Assert.Throws<InvalidOperationException>(() => model.Predict(full.GetRow(0)));

        // A kernel for the new selection must not be fitted to the old columns.
        model.UpdateKernel(new ARDKernel<double>(new Vector<double>(new[] { 1.0, 2.0 })));
        model.Fit(full, y);
        using var reference = new StandardGaussianProcess<double>(new ARDKernel<double>(new Vector<double>(new[] { 1.0, 2.0 })));
        reference.Fit(cut, y);
        Assert.Equal(reference.Predict(cut).ToArray(), model.Predict(full).ToArray());
    }

    [Fact]
    public void WrongSelections_AreRefusedAndChangeNothing()
    {
        var (full, _, y) = Data(fill: 0.5);
        using var process = Process("Standard");
        process.Fit(full, y);
        var regressor = MultiOutput();
        regressor.Train(full, Targets(y));
        foreach (var model in new IFeatureAware[]
                 {
                     process, regressor, new VectorModel<double>(new Vector<double>(4)), new LinearVectorModel(4),
                     new LinearEmbeddingModel(4, 2),
                 })
        {
            var active = model.GetActiveFeatureIndices().ToArray();
            Assert.Throws<ArgumentException>(() => model.SetActiveFeatureIndices(Array.Empty<int>()));
            Assert.Throws<ArgumentException>(() => model.SetActiveFeatureIndices(new[] { 1, 1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { -1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { 4 }));
            Assert.Equal(active, model.GetActiveFeatureIndices());
        }
    }

    [Fact]
    public void DataOfAnotherWidth_IsRefused()
    {
        var (full, _, y) = Data();
        using var model = Process("Standard");
        model.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Throws<ArgumentException>(() => model.Fit(new Matrix<double>(6, 3), y));
        model.Fit(full, y);

        var error = Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(1, 5)));

        Assert.Contains("5 columns", error.Message);
        Assert.Contains("all 4 columns", error.Message);
    }

    [Fact]
    public void VectorModel_FitsOnlyTheSelectedColumns()
    {
        var (full, cut, y) = Data();
        using var model = new VectorModel<double>(new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0 }));
        using var reference = new VectorModel<double>(new Vector<double>(2));

        model.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Equal(new[] { 0.0, 2.0, 0.0, 4.0 }, model.Coefficients.ToArray());
        model.Train(full, y);
        reference.Train(cut, y);

        Assert.Equal(new[] { 0.0, reference.Coefficients[1], 0.0, reference.Coefficients[0] }, model.Coefficients.ToArray());
        Assert.Equal(reference.Intercept, model.Intercept);
        var expected = reference.Predict(cut).ToArray();
        Assert.Equal(expected, model.Predict(full).ToArray());
        Assert.Equal(expected, model.Predict(cut).ToArray());
        Assert.Equal(expected, ((VectorModel<double>)model.DeepCopy()).Predict(full).ToArray());
        Assert.Equal(expected, model.WithParameters(model.GetParameters()).Predict(full).ToArray());
        Assert.Equal(expected[2], model.Evaluate(full.GetRow(2)), 12);

        var gradient = model.ComputeGradients(full, new Vector<double>(6)).ToArray();
        var referenceGradient = reference.ComputeGradients(cut, new Vector<double>(6)).ToArray();
        Assert.Equal(new[] { 0.0, referenceGradient[1], 0.0, referenceGradient[0], referenceGradient[2] }, gradient);

        using var loaded = new VectorModel<double>(new Vector<double>(4));
        loaded.Deserialize(model.Serialize());
        loaded.Train(full, y);
        Assert.Equal(expected, loaded.Predict(full).ToArray());
    }

    [Fact]
    public void LinearVectorModel_LearnsOnlyFromTheSelectedColumns()
    {
        var (full, cut, y) = Data();
        var model = new LinearVectorModel(4);
        var reference = new LinearVectorModel(2);
        var start = model.GetParameters().ToArray();
        reference.SetParameters(new Vector<double>(new[] { start[3], start[1], start[4] }));
        model.SetActiveFeatureIndices(new[] { 3, 1 });

        model.Train(full, y);
        reference.Train(cut, y);

        var expected = reference.Predict(cut).ToArray();
        AssertClose(expected, model.Predict(full).ToArray());
        AssertClose(expected, model.Predict(cut).ToArray());
        Assert.Equal(start[0], model.GetParameters()[0]);
        Assert.Equal(start[2], model.GetParameters()[2]);
        Assert.Equal(0.0, model.GetFeatureImportance()["feature_0"]);

        var loaded = new LinearVectorModel(4);
        RoundTrip(model, loaded);
        Assert.Equal(new[] { 3, 1 }, loaded.GetActiveFeatureIndices());
        AssertClose(expected, loaded.Predict(full).ToArray());
        AssertClose(expected, ((LinearVectorModel)model.DeepCopy()).Predict(full).ToArray());
        AssertClose(expected, model.WithParameters(model.GetParameters()).Predict(full).ToArray());
    }

    [Fact]
    public void LinearEmbeddingModel_LearnsOnlyFromTheSelectedColumns()
    {
        var (full, cut, _) = Data();
        var model = new LinearEmbeddingModel(4, 2);
        var reference = new LinearEmbeddingModel(2, 2);
        var w = model.GetParameters().ToArray();
        reference.SetParameters(new Vector<double>(new[] { w[3], w[1], w[7], w[5], w[8], w[9] }));
        model.SetActiveFeatureIndices(new[] { 3, 1 });
        var target = new Tensor<double>(new[] { 6, 2 });

        model.Train(full, target);
        reference.Train(cut, target);

        var expected = reference.Predict(cut).ToArray();
        AssertClose(expected, model.Predict(full).ToArray());
        AssertClose(expected, model.Predict(cut).ToArray());
        Assert.Equal(w[4], model.GetParameters()[4]);

        var loaded = new LinearEmbeddingModel(4, 2);
        RoundTrip(model, loaded);
        Assert.Equal(new[] { 3, 1 }, loaded.GetActiveFeatureIndices());
        AssertClose(expected, loaded.Predict(full).ToArray());
    }

    [Fact]
    public void MultiOutputRegressor_TrainsEveryHeadOnTheSelectedColumns()
    {
        var (full, cut, y) = Data();
        var model = MultiOutput();
        var reference = MultiOutput();
        model.SetActiveFeatureIndices(new[] { 3, 1 });

        model.Train(full, Targets(y));
        reference.Train(cut, Targets(y));

        var expected = reference.Predict(cut).ToArray();
        Assert.Equal(expected, model.Predict(full).ToArray());
        Assert.Equal(expected, model.Predict(cut).ToArray());
        Assert.Equal(expected, model.Clone().Predict(full).ToArray());
        Assert.False(model.IsFeatureUsed(0));
        Assert.True(model.IsFeatureUsed(3));
        var importance = model.GetFeatureImportance();
        var referenceImportance = reference.GetFeatureImportance();
        Assert.Equal(referenceImportance["Feature_0"], importance["Feature_3"]);
        Assert.Equal(referenceImportance["Feature_1"], importance["Feature_1"]);
        Assert.Equal(0.0, importance["Feature_0"]);

        var loaded = MultiOutput();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(full).ToArray());
        loaded.Train(full, Targets(y));
        Assert.Equal(expected, loaded.Predict(full).ToArray());

        model.SetActiveFeatureIndices(new[] { 1 });
        Assert.Throws<InvalidOperationException>(() => model.Predict(full));
    }

    private static MultiOutputRegressor<double> MultiOutput() => new(() => new MultipleRegression<double>());

    private static Matrix<double> Targets(Vector<double> y)
    {
        var targets = new Matrix<double>(y.Length, 2);
        for (int i = 0; i < y.Length; i++)
        {
            targets[i, 0] = y[i];
            targets[i, 1] = 1.0 - (2.0 * y[i]);
        }

        return targets;
    }

    private static GaussianProcessBase<double> Process(string name)
    {
        var kernel = new GaussianKernel<double>(1.0);
        return name switch
        {
            "MultiOutput" => new MultiOutputGaussianProcess<double>(kernel),
            "MultiTask" => new MultiTaskGaussianProcess<double>(kernel, 1),
            "StudentT" => new StudentTGaussianProcess<double>(kernel),
            _ => new StandardGaussianProcess<double>(kernel),
        };
    }

    /// <summary>Four columns of which 3 and 1 matter; those two alone, in that order; and a target.</summary>
    private static (Matrix<double> Full, Matrix<double> Cut, Vector<double> Y) Data(double fill = double.NaN)
    {
        double[] a = { 0.0, 1.0, 2.0, 3.0, 4.0, 5.0 };
        double[] b = { 0.5, -1.0, 0.3, 2.0, -0.7, 1.1 };
        var full = new Matrix<double>(6, 4);
        var cut = new Matrix<double>(6, 2);
        var y = new Vector<double>(6);
        for (int i = 0; i < 6; i++)
        {
            full[i, 0] = full[i, 2] = fill;
            full[i, 1] = cut[i, 1] = a[i];
            full[i, 3] = cut[i, 0] = b[i];
            y[i] = Math.Sin(a[i]) + b[i];
        }

        return (full, cut, y);
    }

    private static void RoundTrip<TOutput>(
        ModelBase<double, Matrix<double>, TOutput> from, ModelBase<double, Matrix<double>, TOutput> to)
    {
        using var stream = new MemoryStream();
        from.SaveState(stream);
        stream.Position = 0;
        to.LoadState(stream);
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 12);
        }
    }

    private static MethodInfo? DeclaredSetter(Type type) => type.GetMethod(
        nameof(IFeatureAware.SetActiveFeatureIndices),
        BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly,
        null,
        new[] { typeof(IEnumerable<int>) },
        null);

    private static IEnumerable<Type> DeclaringTypes() => typeof(ModelBase<,,>).Assembly.GetTypes()
        .Where(type => !type.IsInterface && DeclaredSetter(type) is not null);
}
