using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AutoML;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.GaussianProcesses;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.MetaLearning.Models;
using AiDotNet.Models;
using AiDotNet.Optimizers;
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
        "ExpressionTree`3", "MultiLabelClassifierBase`1", "NeuralNetworkBase`1",
        "NonLinearRegressionBase`1", "OnlineLearningModelBase`1", "RegressionBase`1", "SurvivalModelBase`1",
        "TimeSeriesModelBase`1",
    };

    // The classes that follow it: they use the selection, pass it to the model they wrap, or refuse it.
    private static readonly string[] Done =
    {
        "AudioNeuralNetworkBase`1", "AutoMLEnsembleModel`1", "DefendedModel`3", "FSDPModel`3", "GaussianProcessBase`1",
        "GeneralizedAdditiveModel`1", "LinearEmbeddingModel",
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
    public void ListOfClassesStillToDo_CanOnlyShrink() => Assert.True(NotYet.Length <= 13);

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

        // Full-width inputs cannot disambiguate reordered columns from an already-selected matrix.
        Assert.Throws<ArgumentException>(() => model.SetActiveFeatureIndices(new[] { 2, 0, 1, 3 }));
        Assert.Equal(new[] { 0, 1, 2, 3 }, model.GetActiveFeatureIndices());
        Assert.Equal(before, model.Predict(full).ToArray());

        model.SetActiveFeatureIndices(new[] { 0, 1, 2, 3 });
        Assert.Equal(before, model.Predict(full).ToArray());

        model.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Throws<InvalidOperationException>(() => model.Predict(full));
        Assert.Throws<InvalidOperationException>(() => model.Predict(full.GetRow(0)));

        // A kernel for the new selection must not be fitted to the old columns.
        model.UpdateKernel(new GaussianKernel<double>(2.0));
        model.Fit(full, y);
        using var reference = new StandardGaussianProcess<double>(new GaussianKernel<double>(2.0));
        reference.Fit(cut, y);
        Assert.Equal(reference.Predict(cut).ToArray(), model.Predict(full).ToArray());

        // A proper subset keeps the caller's order. Repeating it reuses the fit, reversing it invalidates it.
        model.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Equal(reference.Predict(cut).ToArray(), model.Predict(full).ToArray());
        model.SetActiveFeatureIndices(new[] { 1, 3 });
        Assert.Equal(new[] { 1, 3 }, model.GetActiveFeatureIndices());
        Assert.Throws<InvalidOperationException>(() => model.Predict(full));
        model.Fit(full, y);
        Assert.Equal(model.Predict(full).ToArray(), model.Predict(cut.GetColumns(new[] { 1, 0 })).ToArray());
    }

    public static IEnumerable<object[]> KernelsForFourFeatures()
    {
        var rbf = new GaussianKernel<double>(1.0);
        Vector<double> V(params double[] values) => new(values);
        IKernelFunction<double> Ard(params double[] scales) => new ARDKernel<double>(V(scales));
        var grid = Enumerable.Range(0, 4).Select(k => V(-3 - k, 0, 3 + k, 6 + (2 * k))).ToArray();
        var points = new Matrix<double>(new double[,] { { 9, 1, 9, 2 }, { 9, 3, 9, 0 } });
        var cutPoints = new Matrix<double>(new double[,] { { 2, 1 }, { 0, 3 } });

        // The kernel for columns 0 to 3, and the one it must equal on columns 3 and 1.
        yield return new object[] { Ard(9, 2, 9, 3), Ard(3, 2) };
        yield return new object[]
        {
            new ScaleKernel<double>(new SumKernel<double>(Ard(9, 2, 9, 3), new ProductKernel<double>(rbf, Ard(9, 5, 9, 4))), 2.0),
            new ScaleKernel<double>(new SumKernel<double>(Ard(3, 2), new ProductKernel<double>(rbf, Ard(4, 5))), 2.0),
        };
        yield return new object[]
        {
            new AdditiveStructureKernel<double>(
                new[] { Ard(9, 2), rbf, rbf }, new[] { new[] { 0, 1 }, new[] { 2 }, new[] { 3 } }, V(0.5, 7, 2)),
            new AdditiveStructureKernel<double>(new[] { Ard(2), rbf }, new[] { new[] { 1 }, new[] { 0 } }, V(0.5, 2)),
        };
        yield return new object[]
        {
            new ProductStructureKernel<double>(new[] { Ard(9, 2), Ard(9, 3) }, new[] { new[] { 0, 1 }, new[] { 2, 3 } }),
            new ProductStructureKernel<double>(new[] { Ard(2), Ard(3) }, new[] { new[] { 1 }, new[] { 0 } }),
        };
        yield return new object[]
        {
            new CylindricalKernel<double>(Ard(9, 2), new[] { 0, 1 }, new[] { 2, 3 }, V(9, 5), V(9, 1.5)),
            new CylindricalKernel<double>(Ard(2), new[] { 1 }, new[] { 0 }, V(5), V(1.5)),
        };
        yield return new object[]
        {
            new GridKernel<double>(new[] { rbf, Ard(2), rbf, Ard(3) }, grid),
            new GridKernel<double>(new[] { Ard(3), Ard(2) }, new[] { grid[3], grid[1] }),
        };
        yield return new object[]
        {
            new InducingPointKernel<double>(Ard(9, 2, 9, 3), points), new InducingPointKernel<double>(Ard(3, 2), cutPoints),
        };
    }

    [Theory]
    [MemberData(nameof(KernelsForFourFeatures))]
    public void KernelSettings_AreWrittenForTheFullData(
        IKernelFunction<double> full, IKernelFunction<double> expected)
    {
        var a = new Vector<double>(new[] { 0.4, -1.0 });
        var b = new Vector<double>(new[] { 1.7, 0.6 });
        var selected = full.SelectColumns(new[] { 3, 1 }, 4);

        Assert.Equal(expected.Calculate(a, b), selected.Calculate(a, b), 12);
        Assert.Equal(expected.Calculate(a, a), selected.Calculate(a, a), 12);
    }

    [Theory]
    [InlineData(100)]
    [InlineData(3)]
    public void RandomFeatureKernel_LeavesOutTheFrequenciesOfOtherColumns(int features)
    {
        var kernel = new RFFKernel<double>(4, features, seed: 7);
        var a = new Vector<double>(new[] { 0.0, -1.0, 0.0, 0.4 });
        var b = new Vector<double>(new[] { 0.0, 0.6, 0.0, 1.7 });

        double cut = kernel.SelectColumns(new[] { 3, 1 }, 4).Calculate(
            new Vector<double>(new[] { 0.4, -1.0 }), new Vector<double>(new[] { 1.7, 0.6 }));

        Assert.Equal(kernel.Calculate(a, b), cut, 12);
    }

    [Fact]
    public void GaussianProcess_PicksTheLengthScalesOfTheSelectedColumns()
    {
        var (full, cut, y) = Data();
        using var model = new StandardGaussianProcess<double>(
            new ARDKernel<double>(new Vector<double>(new[] { 9.0, 2.0, 9.0, 3.0 })));
        using var reference = new StandardGaussianProcess<double>(
            new ARDKernel<double>(new Vector<double>(new[] { 3.0, 2.0 })));
        model.SetActiveFeatureIndices(new[] { 3, 1 });

        model.Fit(full, y);
        reference.Fit(cut, y);
        Assert.Equal(reference.Predict(cut).ToArray(), model.Predict(full).ToArray());

        // Data that is already cut works as well.
        model.Fit(cut, y);
        Assert.Equal(reference.Predict(cut).ToArray(), model.Predict(cut).ToArray());
    }

    [Fact]
    public void RefittingOnLeadingColumns_KeepsTheKnownFullWidth()
    {
        var (_, cut, y) = Data();
        var full = new Matrix<double>(cut.Rows, 5);
        for (int i = 0; i < cut.Rows; i++)
        {
            full[i, 0] = cut[i, 0];
            full[i, 1] = cut[i, 1];
        }
        using var process = new StandardGaussianProcess<double>(
            new ARDKernel<double>(new Vector<double>(new[] { 2.0, 3.0, 5.0, 7.0, 11.0 })));
        process.Fit(full, y);
        process.SetActiveFeatureIndices(new[] { 0, 1 });
        process.Fit(cut, y);
        using var reference = new StandardGaussianProcess<double>(
            new ARDKernel<double>(new Vector<double>(new[] { 2.0, 3.0 })));
        reference.Fit(cut, y);
        AssertClose(reference.Predict(cut).ToArray(), process.Predict(full).ToArray());
        AssertClose(reference.Predict(cut).ToArray(), process.Predict(cut).ToArray());

        using var heads = MultiOutput();
        heads.SetActiveFeatureIndices(new[] { 0, 1 });
        heads.Train(full, Targets(y));
        heads.Train(cut, Targets(y));
        Assert.Equal(heads.Predict(cut).ToArray(), heads.Predict(full).ToArray());
        Assert.Throws<ArgumentException>(() => heads.Predict(new Matrix<double>(1, 4)));
    }

    [Fact]
    public void UnsupportedSelection_PreservesTheExistingFit()
    {
        var (full, _, y) = Data(fill: 0.5);
        var kernel = new GibbsKernel<double>(_ => 1.0);
        Assert.Same(kernel, kernel.SelectColumns(new[] { 0, 1, 2, 3 }, 4));
        // Dropping an unrelated group must leave the Gibbs component's two inputs unchanged.
        var composite = new AdditiveStructureKernel<double>(
            new IKernelFunction<double>[] { kernel, new GaussianKernel<double>(1.0) },
            new[] { new[] { 0, 1 }, new[] { 2, 3 } });
        var retained = composite.SelectColumns(new[] { 0, 1 }, 4);
        var a = new Vector<double>(new[] { 1.0, 2.0 });
        var b = new Vector<double>(new[] { 2.0, 3.0 });
        Assert.Equal(kernel.Calculate(a, b), retained.Calculate(a, b), 12);
        using var process = new StandardGaussianProcess<double>(kernel);
        process.Fit(full, y);
        var before = process.Predict(full).ToArray();
        Assert.Throws<NotSupportedException>(() => process.SetActiveFeatureIndices(new[] { 3, 1 }));
        Assert.Equal(new[] { 0, 1, 2, 3 }, process.GetActiveFeatureIndices());
        Assert.Equal(before, process.Predict(full).ToArray());
    }

    [Fact]
    public void UpdatingTheSameKernelInstance_ReplacesTheSelectedKernel()
    {
        var (full, cut, y) = Data();
        var scale = new ScaleKernel<double>(new ARDKernel<double>(4));
        using var process = new StandardGaussianProcess<double>(scale);
        process.SetActiveFeatureIndices(new[] { 3, 1 });
        process.Fit(full, y);
        scale.OutputScale = 5.0;
        process.UpdateKernel(scale);
        using var reference = new StandardGaussianProcess<double>(new ScaleKernel<double>(new ARDKernel<double>(2), 5.0));
        reference.Fit(cut, y);
        AssertClose(reference.Predict(cut).ToArray(), process.Predict(full).ToArray());
    }

    [Fact]
    public void SelectedProcesses_OnlyExposeCurrentTrainingResults()
    {
        var (full, _, y) = Data();
        var kernel = new GaussianKernel<double>(1.0);
        using var sparse = new SparseVariationalGaussianProcess<double>(kernel, numInducingPoints: 2, maxIterations: 1);
        sparse.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Throws<InvalidOperationException>(() => sparse.ComputeELBO());
        sparse.Fit(full, y);
        double elbo = sparse.ComputeELBO();
        Assert.False(double.IsNaN(elbo) || double.IsInfinity(elbo));

        using var noisy = new HeteroscedasticGaussianProcess<double>(kernel, maxIterations: 1);
        noisy.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Null(noisy.GetNoiseVariances());
        noisy.Fit(full, y);
        Assert.NotNull(noisy.GetNoiseVariances());
        noisy.SetActiveFeatureIndices(new[] { 1 });
        Assert.Throws<InvalidOperationException>(() => noisy.GetNoiseVariances());

        using var sampled = new GPWithMCMC<double>(kernel, numSamples: 2, burnIn: 1, thinning: 1, seed: 123);
        sampled.SetActiveFeatureIndices(new[] { 3, 1 });
        sampled.Fit(full, y);
        Assert.True(sampled.IsTrained);
        Assert.Equal(2, sampled.NumStoredSamples);
        sampled.SetActiveFeatureIndices(new[] { 1 });
        Assert.False(sampled.IsTrained);
        Assert.Equal(0, sampled.NumStoredSamples);
    }

    [Fact]
    public void LengthScalesForTheSelectedColumnsOnly_AreRefused()
    {
        var (full, cut, y) = Data();
        using var model = new StandardGaussianProcess<double>(
            new ARDKernel<double>(new Vector<double>(new[] { 3.0, 2.0 })));
        model.SetActiveFeatureIndices(new[] { 3, 1 });

        var error = Assert.Throws<ArgumentException>(() => model.Fit(full, y));

        Assert.Contains("every column of the full data", error.Message);
        Assert.Throws<ArgumentException>(() => model.Fit(cut, y));
    }

    [Fact]
    public void LinearModels_ANewSelectionDiscardsTheFit()
    {
        var (full, cut, y) = Data(fill: 0.5);
        using var vector = new VectorModel<double>(new Vector<double>(4));
        vector.Train(new Matrix<double>(new double[,]
            { { 1, 0, 0, 2 }, { 0, 1, 0, 1 }, { 0, 0, 1, 5 }, { 1, 1, 0, 0 }, { 2, 0, 1, 1 }, { 0, 3, 1, 1 } }), y);
        vector.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Throws<InvalidOperationException>(() => vector.Predict(full));
        using var loaded = new VectorModel<double>(new Vector<double>(4));
        loaded.Deserialize(vector.Serialize());
        Assert.Throws<InvalidOperationException>(() => loaded.Predict(full));
        using var reference = new VectorModel<double>(new Vector<double>(2));
        reference.Train(cut, y);
        foreach (var model in new[] { vector, loaded })
        {
            model.Train(full, y);
            Assert.Equal(reference.Predict(cut).ToArray(), model.Predict(full).ToArray());
        }

        var linear = new LinearVectorModel(4);
        linear.Train(full, y);
        linear.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Equal(new LinearVectorModel(4).GetParameters().ToArray(), linear.GetParameters().ToArray());

        var embedding = new LinearEmbeddingModel(4, 2);
        embedding.Train(full, new Tensor<double>(new[] { 6, 2 }));
        embedding.SetActiveFeatureIndices(new[] { 3, 1 });
        Assert.Equal(new LinearEmbeddingModel(4, 2).GetParameters().ToArray(), embedding.GetParameters().ToArray());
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
            Assert.Throws<ArgumentException>(() => model.SetActiveFeatureIndices(new[] { 3, 2, 1, 0 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { -1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { 4 }));
            Assert.Equal(active, model.GetActiveFeatureIndices());
        }
    }

    [Fact]
    public void FullWidthPermutationBeforeTheFirstFit_IsRejectedWhenWidthBecomesKnown()
    {
        var (full, _, y) = Data(fill: 0.5);
        using var process = Process("Standard");
        using var heads = MultiOutput();
        process.SetActiveFeatureIndices(new[] { 3, 2, 1, 0 });
        heads.SetActiveFeatureIndices(new[] { 3, 2, 1, 0 });
        Assert.Throws<ArgumentException>(() => process.Fit(full, y));
        Assert.Throws<ArgumentException>(() => heads.Train(full, Targets(y)));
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
        using var replacement = model.WithParameters(new Vector<double>(new[] { 99.0, 2.0, 99.0, 4.0 }));
        var predictions = replacement.Predict(full).ToArray();
        Assert.Equal(replacement.Predict(cut).ToArray(), predictions);
        Assert.Equal(4.0 * cut[0, 0] + 2.0 * cut[0, 1], predictions[0], 12);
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

    private sealed class SelectionOptimizer : GradientDescentOptimizer<double, Matrix<double>, Vector<double>>
    {
        internal SelectionOptimizer(VectorModel<double> model) : base(model) { }

        internal void Select(VectorModel<double> model) => ApplyFeatureSelection(model, new List<int> { 1 });
    }

    [Fact]
    public void OptimizerSelection_PreservesCurrentParametersAndAcceptsExplicitZeros()
    {
        var (_, cut, y) = Data();
        using var vector = new VectorModel<double>(new Vector<double>(2));
        vector.Train(cut, y);
        double coefficient = vector.Coefficients[1], intercept = vector.Intercept;
        new SelectionOptimizer(vector).Select(vector);
        var prediction = vector.Predict(cut);
        for (int i = 0; i < cut.Rows; i++) Assert.Equal(coefficient * cut[i, 1] + intercept, prediction[i], 10);
        vector.SetActiveFeatureIndices(new[] { 0 });
        Assert.Throws<InvalidOperationException>(() => vector.Predict(cut));
        vector.SetParameters(new Vector<double>(3));
        Assert.Equal(new double[cut.Rows], vector.Predict(cut).ToArray());
    }

    private sealed class TrackedVector : VectorModel<double>
    {
        internal TrackedVector(int width) : base(new Vector<double>(Enumerable.Repeat(1.0, width).ToArray())) { }
        internal TrackedVector? Copy { get; private set; }
        internal bool Disposed { get; private set; }
        public override IFullModel<double, Matrix<double>, Vector<double>> DeepCopy() => Copy = new TrackedVector(FeatureCount);
        protected override void Dispose(bool disposing)
        {
            Disposed |= disposing;
            base.Dispose(disposing);
        }
    }

    [Fact]
    public void Ensemble_RejectsInvalidSelectionWithoutChangingAnyMember()
    {
        using var first = new TrackedVector(4);
        using var second = new TrackedVector(2);
        using var ensemble = new AutoMLEnsembleModel<double>(new[] { first, second }, PredictionType.Regression);
        Assert.Throws<ArgumentOutOfRangeException>(() => ensemble.SetActiveFeatureIndices(new[] { 3 }));
        Assert.Same(first, ensemble.Members[0]);
        Assert.Same(second, ensemble.Members[1]);
        Assert.Equal(new[] { 0, 1, 2, 3 }, first.GetActiveFeatureIndices());
        Assert.True(first.Copy?.Disposed);
        Assert.True(second.Copy?.Disposed);
        Assert.False(first.Disposed || second.Disposed);
    }

    [Fact]
    public void Ensemble_OwnsOnlyCopiesMadeForSelections()
    {
        using var original = new TrackedVector(3);
        TrackedVector second;
        using (var ensemble = new AutoMLEnsembleModel<double>(new[] { original }, PredictionType.Regression))
        {
            ensemble.SetActiveFeatureIndices(new[] { 0 });
            var first = Assert.IsType<TrackedVector>(Assert.Single(ensemble.Members));
            Assert.False(first.Disposed);
            ensemble.SetActiveFeatureIndices(new[] { 1 });
            second = Assert.IsType<TrackedVector>(Assert.Single(ensemble.Members));
            Assert.True(first.Disposed);
            Assert.False(second.Disposed);
        }
        Assert.True(second.Disposed);
        Assert.False(original.Disposed);
    }

    [Fact]
    public void MultiOutputRegressor_RetiresHeadsOnSelectionChange()
    {
        var (_, cut, y) = Data();
        var heads = new List<TrackedVector>();
        using var model = new MultiOutputRegressor<double>(() =>
        {
            var head = new TrackedVector(2);
            heads.Add(head);
            return head;
        });
        model.Train(cut, Targets(y));
        Assert.Equal(2, heads.Count);
        model.SetActiveFeatureIndices(new[] { 1 });
        Assert.All(heads, head => Assert.True(head.Disposed));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(3)]
    [InlineData(int.MaxValue)]
    public void MultiOutputRegressor_RejectsInvalidSavedSelectionCounts(int count)
    {
        using var model = MultiOutput();
        model.SetActiveFeatureIndices(new[] { 1 });
        using var payload = new MemoryStream();
        using var writer = new BinaryWriter(payload);
        writer.Write(0); // no heads
        writer.Write(0x4C455346); // selection marker
        writer.Write(2); // full input width
        writer.Write(count);
        writer.Write(1);
        Assert.Throws<InvalidDataException>(() => model.Deserialize(payload.ToArray()));
        Assert.Equal(new[] { 1 }, model.GetActiveFeatureIndices());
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
