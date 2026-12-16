using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Deployment.Export;
using AiDotNet.Deployment.Export.Onnx;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Onnx.Protobuf;
using AiDotNet.Tensors.LinearAlgebra;
#if !NET471
using Microsoft.ML.OnnxRuntime;
using OrtDenseTensor = Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>;
#endif
using Xunit;

namespace AiDotNet.Tests.Onnx;

/// <summary>
/// Issue #2948: the three ONNX export paths (legacy <see cref="OnnxExporter"/>, the deployment
/// <see cref="OnnxModelExporter{T, TInput, TOutput}"/> and the layer-level <c>ConvertToOnnx</c>) must write valid
/// models (opset imported, real operators and weights, output shape equal to what the graph computes) whose
/// outputs match <c>model.Predict</c> on the issue's three networks.
/// </summary>
public class OnnxExportPathParityTests
{
    private const int Batch = 5;
    private const int Features = 4;

    // The issue's three networks.
    private static NeuralNetwork<double> BuildNetwork(int which)
    {
        var layers = which switch
        {
            0 => new List<ILayer<double>>
            {
                new DenseLayer<double>(8, (IActivationFunction<double>)new TanhActivation<double>()),
                new DenseLayer<double>(3, (IActivationFunction<double>)new IdentityActivation<double>()),
            },
            1 => new List<ILayer<double>>
            {
                new DenseLayer<double>(8, (IActivationFunction<double>)new IdentityActivation<double>()),
                new ActivationLayer<double>((IActivationFunction<double>)new SigmoidActivation<double>()),
                new DenseLayer<double>(3, (IActivationFunction<double>)new IdentityActivation<double>()),
            },
            _ => new List<ILayer<double>>
            {
                new DenseLayer<double>(8, (IActivationFunction<double>)new TanhActivation<double>()),
                new DenseLayer<double>(3, (IVectorActivationFunction<double>)new SoftmaxActivation<double>()),
            },
        };
        var arch = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: Features, outputSize: 3, layers: layers);
        return new NeuralNetwork<double>(arch);
    }

    private static Tensor<double> Input()
    {
        var x = new Tensor<double>(new[] { Batch, Features });
        for (int i = 0; i < Batch; i++)
        {
            for (int j = 0; j < Features; j++)
            {
                x[i, j] = Math.Sin(0.7 * i + 1.3 * j) * 1.5;
            }
        }
        return x;
    }

    private static string[] ExpectedOps(int which) => which switch
    {
        0 => new[] { "Gemm", "Tanh", "Gemm", "Identity" },
        1 => new[] { "Gemm", "Sigmoid", "Gemm", "Identity" },
        _ => new[] { "Gemm", "Tanh", "Gemm", "Softmax", "Identity" },
    };

    private static byte[] ExportLegacy(NeuralNetwork<double> net)
        => OnnxExporter.ExportToBytes(net, new[] { Batch, Features });

    private static byte[] ExportDeployment(NeuralNetwork<double> net)
        => new OnnxModelExporter<double, Tensor<double>, Tensor<double>>()
            .ExportToBytes(net, new ExportConfiguration { UseDynamicShapes = true });

    private static void AssertValidModel(byte[] bytes, int which, long minimumOpset)
    {
        var model = ModelProto.Parser.ParseFrom(bytes);

        // ModelProto field numbers: producer_name = 2, opset_import = 8. With the old numbering onnx read
        // producer_name as garbage and found no opset_import, which onnxruntime refuses to load.
        Assert.Equal("AiDotNet", model.ProducerName);
        var defaultOpset = Assert.Single(model.OpsetImport, o => o.Domain.Length == 0);
        Assert.True(defaultOpset.Version >= minimumOpset, $"opset {defaultOpset.Version} < {minimumOpset}");

        // Real operators (no Identity placeholders for layers), with the embedded activations, and the weights.
        Assert.Equal(ExpectedOps(which), model.Graph.Node.Select(n => n.OpType).ToArray());
        Assert.Equal(4, model.Graph.Initializer.Count);

        // The declared output shape is what the graph computes: [batch, 3], not the input's [batch, 4].
        var output = Assert.Single(model.Graph.Output);
        var dims = output.Type.TensorType.Shape.Dim;
        Assert.Equal(2, dims.Count);
        Assert.Equal(3, dims[1].DimValue);

        if (which == 2)
        {
            var softmax = model.Graph.Node.Single(n => n.OpType == "Softmax");
            var axis = Assert.Single(softmax.Attribute, a => a.Name == "axis");
            Assert.Equal(-1, axis.I);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void LegacyOnnxExporter_ExportsActivationsAndOutputShape(int which)
    {
        var net = BuildNetwork(which);
        _ = net.Predict(Input());
        AssertValidModel(ExportLegacy(net), which, minimumOpset: 17);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void OnnxModelExporter_WritesLoadableModelWithRealLayers(int which)
    {
        var net = BuildNetwork(which);
        _ = net.Predict(Input());
        AssertValidModel(ExportDeployment(net), which, minimumOpset: 13);
    }

    [Fact]
    public void DenseLayer_VectorSoftmax_ExportsSoftmaxAfterGemm()
    {
        var layer = new DenseLayer<double>(3, (IVectorActivationFunction<double>)new SoftmaxActivation<double>());
        _ = layer.Forward(Input());

        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { -1, Features });
        var outputs = layer.ConvertToOnnx(builder, new OnnxLayerInputs("input"));
        var ops = builder.GraphForTesting.Node.Select(n => n.OpType).ToArray();

        Assert.Equal(new[] { "Gemm", "Softmax" }, ops);
        Assert.Equal(builder.GraphForTesting.Node[1].Output[0], outputs.Primary);
    }

    [Fact]
    public void UnsupportedLayer_FailsTheExportInsteadOfBeingDroppedOrReplacedByIdentity()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(8, (IActivationFunction<double>)new IdentityActivation<double>()),
            new LayerNormalizationLayer<double>(),
            new DenseLayer<double>(3, (IActivationFunction<double>)new IdentityActivation<double>()),
        };
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: Features, outputSize: 3, layers: layers));
        _ = net.Predict(Input());

        Assert.Throws<NotSupportedException>(() => ExportLegacy(net));
        Assert.Throws<OnnxExportUnsupportedException>(() => ExportDeployment(net));

        var errors = new OnnxModelExporter<double, Tensor<double>, Tensor<double>>().GetValidationErrors(net);
        Assert.Contains(errors, e => e.Contains("LayerNormalizationLayer"));
    }

    [Fact]
    public void DenseLayer_UnmappedVectorActivation_Throws()
    {
        var layer = new DenseLayer<double>(3, (IVectorActivationFunction<double>)new SparsemaxActivation<double>());
        _ = layer.Forward(Input());

        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { -1, Features });
        Assert.Throws<OnnxExportUnsupportedException>(
            () => layer.ConvertToOnnx(builder, new OnnxLayerInputs("input")));
    }

    private sealed class NegatingIdentityActivation : IdentityActivation<double>
    {
        public override double Activate(double input) => -input;
    }

    [Fact]
    public void Activation_IsMatchedByTypeIdentity_NotByName()
    {
        // A subclass of the built-in identity computes something else; the exporter must not drop it as identity.
        var layer = new DenseLayer<double>(3, (IActivationFunction<double>)new NegatingIdentityActivation());
        _ = layer.Forward(Input());

        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { -1, Features });
        Assert.Throws<OnnxExportUnsupportedException>(
            () => layer.ConvertToOnnx(builder, new OnnxLayerInputs("input")));
    }

    [Fact]
    public void DenseLayer_UnbatchedInput_UsesMatMulAndAdd_NotGemm()
    {
        // Gemm takes rank-2 inputs only; an unbatched [in] input (which Forward accepts) needs MatMul + Add.
        var layer = new DenseLayer<double>(3, (IActivationFunction<double>)new IdentityActivation<double>());
        _ = layer.Forward(Input());

        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { Features });
        _ = layer.ConvertToOnnx(builder, new OnnxLayerInputs("input"));
        Assert.Equal(new[] { "MatMul", "Add" }, builder.GraphForTesting.Node.Select(n => n.OpType).ToArray());
    }

    [Fact]
    public void FlattenLayer_UnbatchedInput_PassesThrough()
    {
        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { Features });
        var outputs = new FlattenLayer<double>().ConvertToOnnx(builder, new OnnxLayerInputs("input"));
        Assert.Equal("input", outputs.Primary);
        Assert.Empty(builder.GraphForTesting.Node);
    }

    [Fact]
    public void InputLayer_ExportsAsPassThrough()
    {
        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        builder.AddFloatInput("input", new[] { -1, Features });
        var outputs = new InputLayer<double>(Features).ConvertToOnnx(builder, new OnnxLayerInputs("input"));
        Assert.Equal("input", outputs.Primary);
    }

    [Fact]
    public void OnnxModelExporter_OpsetBelowWhatTheConvertersWrite_IsRejectedNotRaised()
    {
        var net = BuildNetwork(0);
        _ = net.Predict(Input());
        Assert.Throws<NotSupportedException>(() => new OnnxModelExporter<double, Tensor<double>, Tensor<double>>()
            .ExportToBytes(net, new ExportConfiguration { OpsetVersion = 12 }));
        var model = ModelProto.Parser.ParseFrom(new OnnxModelExporter<double, Tensor<double>, Tensor<double>>()
            .ExportToBytes(net, new ExportConfiguration { OpsetVersion = 15 }));
        Assert.Equal(15, Assert.Single(model.OpsetImport).Version);
    }

#if !NET471
    private static void AssertMatchesPredict(byte[] bytes, NeuralNetwork<double> net)
    {
        var x = Input();
        var expected = net.Predict(x);

        var data = new float[Batch * Features];
        for (int i = 0; i < Batch; i++)
        {
            for (int j = 0; j < Features; j++)
            {
                data[i * Features + j] = (float)x[i, j];
            }
        }

        using var session = new InferenceSession(bytes);
        using var results = session.Run(new[]
        {
            NamedOnnxValue.CreateFromTensor("input", new OrtDenseTensor(data, new[] { Batch, Features })),
        });
        var actual = results.First().AsTensor<float>().ToArray();

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < actual.Length; i++)
        {
            double diff = Math.Abs(expected.GetFlat(i) - actual[i]);
            Assert.True(diff < 1e-5, $"output[{i}]: Predict={expected.GetFlat(i)} vs onnxruntime={actual[i]} (|diff| = {diff})");
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void LegacyOnnxExporter_MatchesPredictInOnnxRuntime(int which)
    {
        var net = BuildNetwork(which);
        _ = net.Predict(Input());
        AssertMatchesPredict(ExportLegacy(net), net);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void OnnxModelExporter_MatchesPredictInOnnxRuntime(int which)
    {
        var net = BuildNetwork(which);
        _ = net.Predict(Input());
        AssertMatchesPredict(ExportDeployment(net), net);
    }
#endif
}
