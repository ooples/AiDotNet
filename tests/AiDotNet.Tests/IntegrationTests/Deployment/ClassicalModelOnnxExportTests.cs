using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Export;
using AiDotNet.Deployment.Export.Onnx;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Onnx;
using AiDotNet.Preprocessing;
using AiDotNet.Regression;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Deployment;

/// <summary>
/// The classical regressors used to be refused by every export ("Model type RidgeRegression`1 is not supported for
/// ONNX export", #2757). Each one now writes its own operators, and every test here runs the exported file in ONNX
/// Runtime and compares it with the model's own prediction: a file that only loads proves nothing.
/// </summary>
public class ClassicalModelOnnxExportTests
{
    private const int Features = 4;

    public static IEnumerable<object[]> Models()
    {
        yield return new object[] { "ridge" };
        yield return new object[] { "multiple" };
        yield return new object[] { "lasso" };
        yield return new object[] { "elastic-net" };
        yield return new object[] { "decision-tree" };
        yield return new object[] { "random-forest" };
        yield return new object[] { "extra-trees" };
        yield return new object[] { "gradient-boosting" };
        yield return new object[] { "svr-rbf" };
        yield return new object[] { "svr-linear" };
        yield return new object[] { "svr-polynomial" };
        yield return new object[] { "svr-sigmoid" };
        yield return new object[] { "svr-laplacian" };
        yield return new object[] { "neural-network-relu" };
        yield return new object[] { "neural-network-tanh" };
        yield return new object[] { "neural-network-leaky-relu" };
        yield return new object[] { "mlp-default" };
        yield return new object[] { "mlp-sigmoid" };
        yield return new object[] { "mlp-elu" };
        foreach (string activation in ElementWiseActivations.Keys) yield return new object[] { "activation-" + activation };
    }

    // Every element-wise activation with an ONNX form beyond the common ones above, as a hidden activation.
    private static readonly Dictionary<string, Func<IActivationFunction<double>>> ElementWiseActivations = new()
    {
        ["BentIdentity"] = () => new BentIdentityActivation<double>(),
        ["CELU"] = () => new CELUActivation<double>(),
        ["ExactGELU"] = () => new ExactGELUActivation<double>(),
        ["GELU"] = () => new GELUActivation<double>(),
        ["Gaussian"] = () => new GaussianActivation<double>(),
        ["HardSigmoid"] = () => new HardSigmoidActivation<double>(),
        ["HardSwish"] = () => new HardSwishActivation<double>(),
        ["HardTanh"] = () => new HardTanhActivation<double>(),
        ["ISRU"] = () => new ISRUActivation<double>(),
        ["LiSHT"] = () => new LiSHTActivation<double>(),
        ["Mish"] = () => new MishActivation<double>(),
        ["PReLU"] = () => new PReLUActivation<double>(),
        ["ReLU6"] = () => new ReLU6Activation<double>(),
        ["SELU"] = () => new SELUActivation<double>(),
        ["SQRBF"] = () => new SQRBFActivation<double>(),
        ["ScaledTanh"] = () => new ScaledTanhActivation<double>(),
        ["SiLU"] = () => new SiLUActivation<double>(),
        ["Swish"] = () => new SwishActivation<double>(),
        ["Sign"] = () => new SignActivation<double>(),
        ["SoftPlus"] = () => new SoftPlusActivation<double>(),
        ["SoftSign"] = () => new SoftSignActivation<double>(),
        // The default threshold of 1 silences every hidden unit on this data and the network predicts a constant;
        // a threshold inside the range of the pre-activations leaves both branches in use.
        ["ThresholdedReLU"] = () => new ThresholdedReLUActivation<double>(0.05),
        ["RReLU"] = () =>
        {
            // Outside training mode the slope is fixed, so there is one function to export.
            var activation = new RReLUActivation<double>();
            activation.SetTrainingMode(false);
            return activation;
        },
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void Exported_model_predicts_what_the_model_predicts(string name)
    {
        var (x, y) = Data(samples: 120, seed: 42);
        var probe = Data(samples: 40, seed: 4242).X;
        var model = Create(name);
        model.Train(x, y);
        var expected = model.Predict(probe);

        byte[] onnx = new OnnxModelExporter<double, Matrix<double>, Vector<double>>().ExportToBytes(model, new ExportConfiguration());
        float[] actual = Run(onnx, probe);

        // The model must have learned something that varies, or a constant graph would pass.
        Assert.True(expected.ToArray().Max() - expected.ToArray().Min() > 0.1, $"{name} predicts a near-constant; the comparison would not discriminate.");
        AssertClose(expected, actual, name);
    }

    [Fact]
    public void Tree_split_on_a_value_float32_cannot_hold_routes_rows_as_the_model_does()
    {
        // 0.1 is not a float32: rounded down, the float input 0.1f (slightly above 0.1) is still at or above the
        // threshold either way, but a threshold just above a float32 value must not round down onto it.
        double below = 0.1f;
        double threshold = below + 1e-12;
        Assert.True(OnnxTreeEnsemble.ThresholdAtOrAbove(threshold) > (float)below);
        Assert.Equal(0.5f, OnnxTreeEnsemble.ThresholdAtOrAbove(0.5));
        Assert.True(OnnxTreeEnsemble.ThresholdAtOrAbove(-0.1f - 1e-12) <= -0.1f);
        Assert.True((double)OnnxTreeEnsemble.ThresholdAtOrAbove(-0.3) >= -0.3);

        // End to end: the split lands between two float32 neighbours; the lower one must go left in both.
        var x = new Matrix<double>(40, 1);
        var y = new Vector<double>(40);
        float low = 1.0f;
        float high = BitConverter.ToSingle(BitConverter.GetBytes(BitConverter.ToInt32(BitConverter.GetBytes(low), 0) + 1), 0);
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

        float[] actual = Run(new OnnxModelExporter<double, Matrix<double>, Vector<double>>().ExportToBytes(tree, new ExportConfiguration()), probe);

        AssertClose(expected, actual, "adjacent-float split");
    }

    [Fact(Timeout = 120000)]
    public async Task Result_exports_to_onnx_and_tflite_and_reads_the_columns_the_model_was_fitted_on()
    {
        var (x, y) = Data(samples: 120, seed: 7);
        var probe = Data(samples: 30, seed: 77).X;
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .BuildAsync();
        var expected = result.Predict(probe);
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet-onnx-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string onnxPath = Path.Combine(directory, "ridge.onnx");
            string tflitePath = Path.Combine(directory, "ridge.tflite");

            Assert.True(result.CanExportToOnnx());
            Assert.True(result.CanExportToTFLite());
            result.ExportToOnnx(onnxPath);
            result.ExportToTFLite(tflitePath);

            // The exported graph takes the caller's full input, as Predict does, whichever columns were selected.
            byte[] onnx = File.ReadAllBytes(onnxPath);
            AssertClose(expected, Run(onnx, probe), "ridge through the builder");

            // The TensorFlow Lite export is a deployment package around the same ONNX model.
            byte[] package = File.ReadAllBytes(tflitePath);
            Assert.True(IndexOf(package, onnx) >= 0, "The TFLite package does not contain the model's ONNX form.");

            using var stream = new MemoryStream();
            result.ExportToOnnx(stream, new OnnxExportOptions { InputNames = new[] { "features" }, OutputNames = new[] { "prediction" } });
            AssertClose(expected, Run(stream.ToArray(), probe, "features", "prediction"), "ridge through the stream export");
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>
    /// A fit on a strict subset of the columns: the exported graph must select those columns from the full input.
    /// </summary>
    [Fact]
    public void Export_selects_the_fitted_columns_from_the_full_input()
    {
        var (x, y) = Data(samples: 120, seed: 3);
        var probe = Data(samples: 20, seed: 33).X;
        int[] selected = { 3, 0 };
        var model = new RidgeRegression<double>();
        model.Train(Columns(x, selected), y);
        var expected = model.Predict(Columns(probe, selected));

        byte[] onnx = OnnxClassicalModelExport.ToBytes(model, null, selected);

        AssertClose(expected, Run(onnx, probe), "ridge on columns 3 and 0");
    }

    [Fact]
    public void Rbf_svr_on_features_sharing_a_large_offset_predicts_what_the_model_predicts()
    {
        // In float32 the norm expansion ||x||² + ||sv||² - 2 x·sv cancels to zero for rows this far from the
        // origin, which turned every kernel value into 1.
        var (x, y) = Data(samples: 120, seed: 42);
        var probe = Data(samples: 40, seed: 4242).X;
        for (int j = 0; j < Features; j++)
        {
            // Kept exactly representable in float32, the graph's input type, so both sides see the same rows.
            for (int i = 0; i < x.Rows; i++) x[i, j] = (float)(x[i, j] + 10000.0);
            for (int i = 0; i < probe.Rows; i++) probe[i, j] = (float)(probe[i, j] + 10000.0);
        }

        var model = Create("svr-rbf");
        model.Train(x, y);
        var expected = model.Predict(probe);

        float[] actual = Run(new OnnxModelExporter<double, Matrix<double>, Vector<double>>().ExportToBytes(model, new ExportConfiguration()), probe);

        Assert.True(expected.ToArray().Max() - expected.ToArray().Min() > 0.1, "The model predicts a near-constant; the comparison would not discriminate.");
        AssertClose(expected, actual, "svr-rbf with offset features");
    }

    [Fact]
    public void An_opset_below_the_graphs_minimum_is_refused()
    {
        var (x, y) = Data(samples: 60, seed: 3);
        var model = Create("svr-rbf");
        model.Train(x, y);

        var error = Assert.Throws<ArgumentException>(() => OnnxClassicalModelExport.ToBytes(
            (IOnnxExportableModel)model, new OnnxExportOptions { OpsetVersion = 11 }, selectedFeatures: null));
        Assert.Contains("13", error.Message);
    }

    [Fact]
    public void A_selection_of_the_leading_columns_still_takes_the_full_input()
    {
        var (x, y) = Data(samples: 120, seed: 9);
        var probe = Data(samples: 20, seed: 99).X;
        var selected = new[] { 0, 1 };
        var model = new RidgeRegression<double>();
        model.Train(Columns(x, selected), y);
        var expected = model.Predict(Columns(probe, selected));

        // The probe has every original column; the graph must pick the first two, as Predict on the result does.
        float[] actual = Run(OnnxClassicalModelExport.ToBytes(model, new OnnxExportOptions(), selected), probe);

        AssertClose(expected, actual, "leading-column selection");
    }

    [Fact]
    public void An_initializer_with_negative_dimensions_is_refused()
    {
        var builder = new OnnxGraphBuilder(new OnnxExportOptions());

        Assert.Throws<ArgumentException>(() => builder.AddInt64Initializer("bad", new long[] { 42 }, new[] { -1, -1 }));
        Assert.Throws<ArgumentException>(() => builder.AddFloatInitializer("bad", new[] { 42f }, new[] { -1, -1 }));
    }

    [Fact]
    public void An_unfitted_model_is_refused_with_the_reason()
    {
        var exporter = new OnnxModelExporter<double, Matrix<double>, Vector<double>>();
        var model = new DecisionTreeRegression<double>();

        Assert.False(exporter.CanExport(model));
        Assert.Contains(exporter.GetValidationErrors(model), e => e.Contains("has not been fitted"));
    }

    /// <summary>
    /// Poisson regression predicts through a log link in its own Predict. Exporting the base class's affine map for
    /// it would give a file that loads and predicts something else, so it says it cannot export.
    /// </summary>
    [Fact]
    public void A_model_with_its_own_prediction_is_refused_rather_than_exported_as_linear()
    {
        var (x, y) = Data(samples: 80, seed: 5);
        var counts = new Vector<double>(y.Length);
        for (int i = 0; i < y.Length; i++) counts[i] = Math.Round(Math.Abs(y[i]));
        var model = new PoissonRegression<double>();
        model.Train(x, counts);
        var exporter = new OnnxModelExporter<double, Matrix<double>, Vector<double>>();

        Assert.False(exporter.CanExport(model));
        Assert.Throws<OnnxExportUnsupportedException>(() => exporter.ExportToBytes(model, new ExportConfiguration()));
    }

    [Fact]
    public void An_activation_without_an_onnx_form_is_named()
    {
        var (x, y) = Data(samples: 60, seed: 9);
        var model = new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = new List<int> { Features, 4, 1 },
            Epochs = 2,
            HiddenActivationFunction = new SoftmaxActivation<double>(),
        });
        model.Train(x, y);
        var exporter = new OnnxModelExporter<double, Matrix<double>, Vector<double>>();

        Assert.False(exporter.CanExport(model));
        var error = Assert.Throws<OnnxExportUnsupportedException>(() => exporter.ExportToBytes(model, new ExportConfiguration()));
        Assert.Contains("SoftmaxActivation", error.Message);
    }

    [Fact]
    public void A_randomized_activation_in_training_mode_is_refused_with_the_reason()
    {
        var (x, y) = Data(samples: 60, seed: 9);
        var model = new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = new List<int> { Features, 4, 1 },
            Epochs = 2,
            HiddenActivationFunction = new RReLUActivation<double>(),
        });
        model.Train(x, y);
        var exporter = new OnnxModelExporter<double, Matrix<double>, Vector<double>>();

        var error = Assert.Throws<OnnxExportUnsupportedException>(() => exporter.ExportToBytes(model, new ExportConfiguration()));
        Assert.Contains("training mode", error.Message);
    }

    internal static IFullModel<double, Matrix<double>, Vector<double>> Create(string name)
    {
        switch (name)
        {
            case "ridge": return new RidgeRegression<double>();
            case "multiple": return new MultipleRegression<double>();
            case "lasso": return new LassoRegression<double>();
            case "elastic-net": return new ElasticNetRegression<double>();
            case "decision-tree": return new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 6, Seed = 1 });
            case "random-forest": return new RandomForestRegression<double>(new RandomForestRegressionOptions { NumberOfTrees = 12, MaxDepth = 6, Seed = 1 });
            case "extra-trees": return new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions { NumberOfTrees = 12, MaxDepth = 6, Seed = 1 });
            case "gradient-boosting": return new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { NumberOfTrees = 40, Seed = 1 });
            case "svr-rbf": return Svr(KernelType.RBF);
            case "svr-linear": return Svr(KernelType.Linear);
            case "svr-polynomial": return Svr(KernelType.Polynomial);
            case "svr-sigmoid": return Svr(KernelType.Sigmoid);
            case "svr-laplacian": return Svr(KernelType.Laplacian);
            case "neural-network-relu": return Network(new ReLUActivation<double>());
            case "neural-network-tanh": return Network(new TanhActivation<double>());
            case "neural-network-leaky-relu": return Network(new LeakyReLUActivation<double>());
            case "mlp-default": return new MultilayerPerceptronRegression<double>(MlpOptions());
            case "mlp-sigmoid":
            {
                var options = MlpOptions();
                options.HiddenVectorActivation = null;
                options.HiddenActivation = new SigmoidActivation<double>();
                return new MultilayerPerceptronRegression<double>(options);
            }

            case "mlp-elu":
            {
                var options = MlpOptions();
                options.HiddenVectorActivation = new ELUActivation<double>();
                return new MultilayerPerceptronRegression<double>(options);
            }

            default:
                if (name.StartsWith("activation-", StringComparison.Ordinal)
                    && ElementWiseActivations.TryGetValue(name.Substring("activation-".Length), out var activation))
                {
                    return Network(activation());
                }

                throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model.");
        }
    }

    private static SupportVectorRegression<double> Svr(KernelType kernel) =>
        new(new SupportVectorRegressionOptions { KernelType = kernel, Gamma = 0.3, Coef0 = 0.5, PolynomialDegree = 2, C = 5.0, MaxIterations = 200 });

    private static NeuralNetworkRegression<double> Network(IActivationFunction<double> hidden) =>
        new(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = new List<int> { Features, 8, 5, 1 },
            Epochs = 60,
            HiddenActivationFunction = hidden,
        });

    private static MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>> MlpOptions() =>
        new() { LayerSizes = new List<int> { Features, 8, 1 }, MaxEpochs = 60 };

    // A smooth nonlinear signal on four features. Every value is a float32, the exported graph's element type, so
    // the comparison measures the graph and not the rounding of its inputs.
    internal static (Matrix<double> X, Vector<double> Y) Data(int samples, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var x = new Matrix<double>(samples, Features);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            for (int j = 0; j < Features; j++) x[i, j] = (float)(random.NextDouble() * 4.0 - 2.0);
            y[i] = 3.0 * x[i, 0] - 2.0 * x[i, 1] + Math.Sin(2.0 * x[i, 2]) + 0.5 * x[i, 3] * x[i, 0] + 4.0;
        }

        return (x, y);
    }

    internal static Matrix<double> Columns(Matrix<double> source, int[] columns)
    {
        var result = new Matrix<double>(source.Rows, columns.Length);
        for (int i = 0; i < source.Rows; i++)
        {
            for (int j = 0; j < columns.Length; j++) result[i, j] = source[i, columns[j]];
        }

        return result;
    }

    private static float[] Run(byte[] onnx, Matrix<double> input, string inputName = "input", string outputName = "output")
    {
        using var session = new InferenceSession(onnx);
        Assert.Equal(inputName, session.InputMetadata.Keys.Single());
        Assert.Equal(outputName, session.OutputMetadata.Keys.Single());
        var tensor = new DenseTensor<float>(new[] { input.Rows, input.Columns });
        for (int i = 0; i < input.Rows; i++)
        {
            for (int j = 0; j < input.Columns; j++) tensor[i, j] = (float)input[i, j];
        }

        using var results = session.Run(new[] { NamedOnnxValue.CreateFromTensor(inputName, tensor) });
        var output = results.Single().AsTensor<float>();
        Assert.Equal(new[] { input.Rows, 1 }, output.Dimensions.ToArray());
        return output.ToArray();
    }

    // The graph is float32; the models here are double. Agreement to a part in ten thousand of the prediction's
    // size is float32 arithmetic, and anything structural (a missing intercept, a swapped branch) is far outside it.
    private static void AssertClose(Vector<double> expected, float[] actual, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double tolerance = 1e-4 * (1.0 + Math.Abs(expected[i]));
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tolerance,
                $"{name}: row {i} predicts {expected[i]} in AiDotNet and {actual[i]} from the exported ONNX model.");
        }
    }

    private static int IndexOf(byte[] haystack, byte[] needle)
    {
        for (int i = 0; i <= haystack.Length - needle.Length; i++)
        {
            int j = 0;
            while (j < needle.Length && haystack[i + j] == needle[j]) j++;
            if (j == needle.Length) return i;
        }

        return -1;
    }
}
