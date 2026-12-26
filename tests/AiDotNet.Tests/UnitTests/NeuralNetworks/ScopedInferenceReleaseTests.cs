using AiDotNet.ActivationFunctions;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The CNNs whose generated stacks keep nothing between Predict calls free their GPU intermediates per call
/// (<c>ReleasesInferenceIntermediates</c>). #2383: DenseNet without it allocated a fresh device buffer per op and grew
/// to 4.6-7.4 GB at b1-b16. Caller-supplied layers may carry a tensor between calls, so they must keep the default.
/// </summary>
/// <remarks>
/// The release is observed through an enclosing <see cref="TensorScope"/> around one Predict. Predict's own scope frees
/// the call's GPU results when it ends and hands only the kept output to the enclosing scope, so that scope then tracks
/// at most the output. Without the release every GPU result of the call lands in the enclosing scope instead. Results
/// on the CPU are never tracked, which is why these run on a GPU.
/// </remarks>
[Collection("NonParallelIntegration")]
public class ScopedInferenceReleaseTests
{
    private const int Size = 32;
    private const int Classes = 10;

    public enum CnnFamily
    {
        DenseNet,
        ResNet,
        Vgg,
    }

    private static NeuralNetworkArchitecture<float> Arch(List<ILayer<float>>? layers) => new(
        inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: Classes,
        layers: layers);

    // Two convolutions before the head, so a stack that does not release leaves several GPU results behind.
    private static List<ILayer<float>> CustomLayers() => new()
    {
        new ConvolutionalLayer<float>(outputDepth: 4, kernelSize: 3, stride: 1, padding: 1,
            activationFunction: new ReLUActivation<float>()),
        new ConvolutionalLayer<float>(outputDepth: 4, kernelSize: 3, stride: 1, padding: 1,
            activationFunction: new ReLUActivation<float>()),
        new FlattenLayer<float>(),
        new DenseLayer<float>(Classes, (IActivationFunction<float>)new IdentityActivation<float>()),
    };

    private static NeuralNetworkBase<float> Build(CnnFamily family, bool custom)
    {
        var arch = Arch(custom ? CustomLayers() : null);
        return family switch
        {
            CnnFamily.DenseNet => new DenseNetNetwork<float>(arch, options: new AiDotNet.NeuralNetworks.Options.DenseNetOptions
            {
                Variant = DenseNetVariant.Custom,
                NumClasses = Classes,
                InputHeight = Size,
                InputWidth = Size,
                InputChannels = 3,
                GrowthRate = 12,
                CompressionFactor = 0.5,
                CustomBlockLayers = [2, 2]
            }),
            CnnFamily.ResNet => new ResNetNetwork<float>(arch, options: new AiDotNet.NeuralNetworks.Options.ResNetOptions { Variant = ResNetVariant.ResNet18, NumClasses = Classes, InputHeight = Size, InputWidth = Size }),
            CnnFamily.Vgg => new VGGNetwork<float>(arch, options: new AiDotNet.NeuralNetworks.Options.VGGOptions { Variant = VGGVariant.VGG11, NumClasses = Classes, InputHeight = Size, InputWidth = Size }),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
    }

    private static Tensor<float> Input()
    {
        var rng = new Random(5);
        var input = new Tensor<float>(new[] { 2, 3, Size, Size });
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);
        return input;
    }

    private static OpenClBackend RequireDevice()
    {
        var backend = new OpenClBackend();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(backend.IsAvailable, "The required OpenCL lane has no usable device.");
        if (!backend.IsAvailable)
        {
            backend.Dispose();
            Skip.If(true, "No OpenCL device is available.");
        }

        return backend;
    }

    /// <summary>
    /// Runs one Predict inside an enclosing scope and returns its values and the number of GPU results the enclosing
    /// scope was left holding.
    /// </summary>
    private static (float[] Values, int ResultsLeft) PredictInEnclosingScope(NeuralNetworkBase<float> network, Tensor<float> input)
    {
        using var enclosing = TensorScope.Begin();
        var output = network.Predict(input);
        int left = enclosing.TrackedCount;
        return (output.ToArray(), left);
    }

    // A fresh model's first GPU Predict creates its lazy weights INSIDE the per-call scope. The scope must free only
    // that call's intermediates, never the weights it saw created, or the second call reads freed buffers.
    [SkippableTheory]
    [InlineData(CnnFamily.DenseNet)]
    [InlineData(CnnFamily.ResNet)]
    [InlineData(CnnFamily.Vgg)]
    [Trait("Category", "GPU")]
    public void Fresh_model_frees_each_predicts_intermediates_and_still_matches_the_cpu(CnnFamily family)
    {
        using var backend = RequireDevice();
        using var direct = new DirectGpuEngine(backend);
        using var gpu = new DirectGpuTensorEngine(direct);
        var prior = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var network = Build(family, custom: false);
            var input = Input();

            var first = network.Predict(input).ToArray();
            var (second, left) = PredictInEnclosingScope(network, input);
            // The call's convolution results were freed when Predict ended; at most the output it kept remains.
            Assert.True(left <= 1, $"{family}: Predict left {left} GPU results alive after it returned.");

            AiDotNetEngine.Current = new CpuEngine();
            var expected = network.Predict(input).ToArray();
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(first[i] - second[i]) <= 1e-5f * Math.Max(1f, Math.Abs(first[i])),
                    $"{family}: second GPU Predict differs at {i}: {second[i]} vs {first[i]}");
                Assert.True(Math.Abs(expected[i] - first[i]) <= 1e-3f * Math.Max(1f, Math.Abs(expected[i])),
                    $"{family}: GPU {first[i]} vs CPU {expected[i]} at {i}");
            }
        }
        finally { AiDotNetEngine.Current = prior; }
    }

    private sealed class DerivedResNet : ResNetNetwork<float>
    {
        public DerivedResNet(NeuralNetworkArchitecture<float> architecture)
            : base(architecture, options: new AiDotNet.NeuralNetworks.Options.ResNetOptions { Variant = ResNetVariant.ResNet18, NumClasses = Classes, InputHeight = Size, InputWidth = Size }) { }
    }

    // The generated stack releases its predict results; a saved and loaded copy rebuilds the same stack and still
    // does. A layer added afterwards has not been checked, nor has a derived model, so neither releases.
    [Theory]
    [InlineData(CnnFamily.DenseNet)]
    [InlineData(CnnFamily.ResNet)]
    [InlineData(CnnFamily.Vgg)]
    public void Only_the_generated_stack_releases_its_predict_results(CnnFamily family)
    {
        var network = Build(family, custom: false);
        Assert.True(network.ReleasesPredictResults);
        network.Predict(Input());   // resolve the lazy weights so the model serializes

        var loaded = Build(family, custom: false);
        loaded.Deserialize(network.Serialize());
        Assert.True(loaded.ReleasesPredictResults, $"{family}: a deserialized copy stopped releasing its predict results.");

        network.Layers.Add(new FlattenLayer<float>());
        Assert.False(network.ReleasesPredictResults, $"{family}: a layer added to the generated stack was trusted.");

        if (family == CnnFamily.ResNet) Assert.False(new DerivedResNet(Arch(null)).ReleasesPredictResults);
    }

    // ResNet builds the paper's network from its configuration and refuses caller-supplied layers, so it can never run
    // a layer whose results must outlive Predict; the custom-layer case below covers the families that accept them.
    [Fact]
    public void ResNet_refuses_custom_layers()
    {
        var ex = Assert.Throws<NotSupportedException>(() => Build(CnnFamily.ResNet, custom: true));
        Assert.Contains("custom layers are not supported", ex.Message);
    }

    // Caller-supplied layers may carry a tensor between calls, so Predict must not free what they produced.
    [SkippableTheory]
    [InlineData(CnnFamily.DenseNet)]
    [InlineData(CnnFamily.Vgg)]
    [Trait("Category", "GPU")]
    public void Custom_layers_keep_their_predict_results(CnnFamily family)
    {
        using var backend = RequireDevice();
        using var direct = new DirectGpuEngine(backend);
        using var gpu = new DirectGpuTensorEngine(direct);
        var prior = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var network = Build(family, custom: true);
            var input = Input();
            network.Predict(input);   // warm: lazy weights, chain validation

            var (_, left) = PredictInEnclosingScope(network, input);
            Assert.True(left > 1, $"{family}: Predict freed the custom layers' results ({left} left to the caller).");
        }
        finally { AiDotNetEngine.Current = prior; }
    }
}
