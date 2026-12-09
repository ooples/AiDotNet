using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Deployment.Export;
using AiDotNet.Deployment.Export.Onnx;
using AiDotNet.Deployment.Mobile.CoreML;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Deployment;

/// <summary>
/// The classical regressors exported to Core ML predict what the models predict.
/// </summary>
/// <remarks>
/// Core ML runs only on Apple platforms, so the exported bytes are read back by
/// <see cref="CoreMLReferenceEvaluator"/>, which follows the published format independently of the writer. The same
/// exported files were also parsed with the protobuf classes of Apple's coremltools 8.1 (no unknown fields in any
/// message) and evaluated against ONNX Runtime in a Linux container; that evaluator was first checked against
/// coremltools' own conversions of a PyTorch module and of scikit-learn tree ensembles.
/// </remarks>
public class ClassicalModelCoreMLExportTests
{
    private const int Features = 4;

    public static IEnumerable<object[]> Models() => ClassicalModelOnnxExportTests.Models();

    [Theory]
    [MemberData(nameof(Models))]
    public void Exported_model_predicts_what_the_model_predicts(string name)
    {
        var (x, y) = ClassicalModelOnnxExportTests.Data(samples: 120, seed: 42);
        var probe = ClassicalModelOnnxExportTests.Data(samples: 40, seed: 4242).X;
        var model = ClassicalModelOnnxExportTests.Create(name);
        model.Train(x, y);
        var expected = model.Predict(probe);

        byte[] coreML = Export(model);

        Assert.True(expected.ToArray().Max() - expected.ToArray().Min() > 0.1, $"{name} predicts a near-constant; the comparison would not discriminate.");
        var description = CoreMLReferenceEvaluator.Describe(coreML);
        Assert.Equal("input", description.InputName);
        Assert.Equal("output", description.OutputName);
        Assert.Equal("AiDotNet", description.Author);
        if (description.IsTreeEnsemble)
        {
            // A tree ensemble takes a vector of doubles and names the feature it predicts, as Core ML's own do.
            Assert.Equal(new long[] { Features }, description.InputShape);
            Assert.Equal(CoreMLReferenceEvaluator.Double, description.InputDataType);
            Assert.Equal("output", description.PredictedFeatureName);
        }
        else
        {
            // The N-dimensional layers the network is written with need specification version 4 (iOS 13).
            Assert.Equal(new long[] { 1, Features }, description.InputShape);
            Assert.Equal(CoreMLReferenceEvaluator.Float32, description.InputDataType);
            Assert.True(description.SpecificationVersion >= 4, $"Specification version {description.SpecificationVersion} predates the layers used.");
        }

        // A tree compares and adds doubles, so it reproduces the model; a network computes in float32.
        AssertClose(expected, Predict(coreML, probe), description.IsTreeEnsemble ? 1e-12 : 1e-4, name);
    }

    [Fact]
    public void Tree_split_between_two_doubles_float32_cannot_tell_apart_routes_rows_as_the_model_does()
    {
        // The two feature values round to the same float32. An ONNX tree, which reads float32, cannot separate them;
        // a Core ML tree reads doubles and must split where the model does.
        double low = 0.1;
        double high = 0.1 + 1e-12;
        Assert.Equal((float)low, (float)high);
        var x = new Matrix<double>(40, 1);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++)
        {
            x[i, 0] = i % 2 == 0 ? low : high;
            y[i] = i % 2 == 0 ? -5.0 : 5.0;
        }

        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 2, Seed = 1 });
        tree.Train(x, y);
        var probe = new Matrix<double>(2, 1);
        probe[0, 0] = low;
        probe[1, 0] = high;
        var expected = tree.Predict(probe);
        Assert.Equal(-5.0, expected[0], 6);
        Assert.Equal(5.0, expected[1], 6);

        AssertClose(expected, Predict(Export(tree), probe), 1e-12, "split between two doubles");

        // Control: written from the ONNX bytes alone, which hold the split as a float32, the two rows fall on the
        // same side. The export above passes because it takes the tree's own split value.
        byte[] onnx = new OnnxModelExporter<double, Matrix<double>, Vector<double>>().ExportToBytes(tree, new ExportConfiguration());
        double[] rounded = Predict(OnnxToCoreMLConverter.Convert(onnx, new CoreMLConfiguration()), probe);
        Assert.Equal(rounded[0], rounded[1]);
    }

    [Theory]
    [InlineData("ridge")]
    [InlineData("svr-rbf")]
    [InlineData("gradient-boosting")]
    public void Export_reads_the_fitted_columns_from_the_full_input(string name)
    {
        var (x, y) = ClassicalModelOnnxExportTests.Data(samples: 120, seed: 3);
        var probe = ClassicalModelOnnxExportTests.Data(samples: 20, seed: 33).X;
        int[] selected = { 2, 0 };
        var model = ClassicalModelOnnxExportTests.Create(name);
        model.Train(ClassicalModelOnnxExportTests.Columns(x, selected), y);
        var expected = model.Predict(ClassicalModelOnnxExportTests.Columns(probe, selected));

        byte[] coreML = new CoreMLExporter<double, Matrix<double>, Vector<double>>()
            .ExportToBytes(model, new ExportConfiguration { SelectedFeatureIndices = selected });

        // The ONNX graph leaves the input width open; Core ML needs one, and gets as many columns as are read.
        var description = CoreMLReferenceEvaluator.Describe(coreML);
        Assert.Equal(3, description.InputShape[description.InputShape.Length - 1]);
        AssertClose(expected, Predict(coreML, ClassicalModelOnnxExportTests.Columns(probe, new[] { 0, 1, 2 })), description.IsTreeEnsemble ? 1e-12 : 1e-4, name);
    }

    [Fact]
    public void A_dense_classifier_graph_predicts_what_onnx_runtime_predicts()
    {
        // The operators a dense network exports with: Gemm with a transposed weight, activations, a softmax.
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        float[] Weights(int count) => Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2.0 - 1.0)).ToArray();
        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { -1, Features });
        var gemm = builder.AddOp(
            "Gemm",
            new[] { "input", builder.AddFloatInitializer("w1", Weights(5 * Features), new[] { 5, Features }), builder.AddFloatInitializer("b1", Weights(5), new[] { 5 }) },
            new[] { "hidden" });
        gemm.Attribute.Add(new AiDotNet.Onnx.Protobuf.AttributeProto { Name = "transB", Type = AiDotNet.Onnx.Protobuf.AttributeProto.Types.AttributeType.Int, I = 1 });
        builder.AddOp("Tanh", new[] { "hidden" }, new[] { "activated" });
        builder.AddOp("MatMul", new[] { "activated", builder.AddFloatInitializer("w2", Weights(5 * 3), new[] { 5, 3 }) }, new[] { "projected" });
        builder.AddOp("Add", new[] { "projected", builder.AddFloatInitializer("b2", Weights(3), new[] { 3 }) }, new[] { "logits" });
        builder.AddOp("Softmax", new[] { "logits" }, new[] { "output" });
        builder.AddFloatOutput("output", new[] { -1, 3 });
        var onnx = builder.Build();
        var probe = ClassicalModelOnnxExportTests.Data(samples: 10, seed: 5).X;

        byte[] coreML = OnnxToCoreMLConverter.Convert(onnx, new CoreMLConfiguration(), null);

        using var session = new Microsoft.ML.OnnxRuntime.InferenceSession(Google.Protobuf.MessageExtensions.ToByteArray(onnx));
        for (int i = 0; i < probe.Rows; i++)
        {
            var row = Enumerable.Range(0, Features).Select(j => probe[i, j]).ToArray();
            var tensor = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(row.Select(value => (float)value).ToArray(), new[] { 1, Features });
            using var results = session.Run(new[] { Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor("input", tensor) });
            float[] expected = results.Single().AsTensor<float>().ToArray();
            double[] actual = CoreMLReferenceEvaluator.PredictAll(coreML, row);
            Assert.Equal(expected.Length, actual.Length);
            Assert.True(expected.Max() - expected.Min() > 1e-3, "The probabilities are near-uniform; the comparison would not discriminate.");
            for (int k = 0; k < expected.Length; k++)
            {
                Assert.True(Math.Abs(expected[k] - actual[k]) <= 1e-5, $"Row {i}, class {k}: ONNX Runtime gives {expected[k]}, the Core ML model {actual[k]}.");
            }
        }
    }

    [Fact]
    public void An_operator_without_a_core_ml_translation_is_named()
    {
        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { -1, Features });
        builder.AddOp("Conv", new[] { "input" }, new[] { "output" });
        builder.AddFloatOutput("output", new[] { -1, Features });

        var error = Assert.Throws<NotSupportedException>(() => OnnxToCoreMLConverter.Convert(builder.Build(), new CoreMLConfiguration(), null));

        Assert.Contains("'Conv'", error.Message);
    }

    [Fact]
    public void An_unfitted_model_is_refused_with_the_reason()
    {
        var error = Assert.Throws<InvalidOperationException>(() => Export(new RidgeRegression<double>()));

        Assert.Contains("not been fitted", error.Message);
    }

    private static byte[] Export(IFullModel<double, Matrix<double>, Vector<double>> model) =>
        new CoreMLExporter<double, Matrix<double>, Vector<double>>().ExportToBytes(model, new ExportConfiguration());

    private static double[] Predict(byte[] coreML, Matrix<double> input)
    {
        var predictions = new double[input.Rows];
        for (int i = 0; i < input.Rows; i++)
        {
            var row = new double[input.Columns];
            for (int j = 0; j < input.Columns; j++) row[j] = input[i, j];
            predictions[i] = CoreMLReferenceEvaluator.Predict(coreML, row);
        }

        return predictions;
    }

    private static void AssertClose(Vector<double> expected, double[] actual, double relative, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double tolerance = relative * (1.0 + Math.Abs(expected[i]));
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tolerance,
                $"{name}: row {i} predicts {expected[i]} in AiDotNet and {actual[i]} from the exported Core ML model.");
        }
    }
}
