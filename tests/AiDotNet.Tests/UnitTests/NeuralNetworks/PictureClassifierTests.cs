using System.IO;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Training;
using VisionMambaOptions = AiDotNet.ComputerVision.Segmentation.Mamba.VisionMambaOptions;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Networks built with their defaults classify and learn RGB pictures, one at a time and in batches.
/// </summary>
public class PictureClassifierTests
{
    private const int Classes = 3;
    private const int Side = 32;

    private static NeuralNetworkArchitecture<float> Pictures(int side = Side) => new(
        inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.ImageClassification,
        inputHeight: side, inputWidth: side, inputDepth: 3, outputSize: Classes);

    // MobileNetV3's factories build the paper's 224x224 network.
    private static int SideOf(string name) => name == "MobileNetV3" ? 224 : Side;

    private static NeuralNetworkBase<float> Create(string name) => name switch
    {
        "MobileNetV3" => MobileNetV3Network<float>.MobileNetV3Small(Classes),
        "Capsule" => new CapsuleNetwork<float>(Pictures(), options: new CapsuleNetworkOptions
        {
            ConvolutionFilters = 8, PrimaryCapsuleChannels = 2, PrimaryCapsuleDimension = 4, ClassCapsuleDimension = 4,
            DecoderFirstHiddenSize = 8, DecoderSecondHiddenSize = 8,
        }),
        "Residual" => new ResidualNeuralNetwork<float>(Pictures()),
        "Spiking" => new SpikingNeuralNetwork<float>(Pictures(), vectorActivation: null),
        "Sparse" => new SparseNeuralNetwork<float>(Pictures()),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    // MobileNetV3's own optimizer is the paper's: RMSProp at 0.1 for batches of 4096 (Howard et al. 2019, Sec. 6.1.1), fitted
    // to each batch by the linear scaling rule. At these three pictures that is 0.1 x 3 / 4096 = 7.3e-5, and TensorFlow's mean
    // square starts at 1, so for the first tens of steps a weight moves by about the rate times its gradient: 31 steps are
    // nowhere near the paper's regime, which states no rate for small batches. The network is given Adam at Kingma and Ba's
    // 1e-3 through its public constructor instead; its loss stays the default one this test is about.
    private static NeuralNetworkBase<float> CreateForThreePictures(string name)
        => name != "MobileNetV3" ? Create(name) : new MobileNetV3Network<float>(
            new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: Classes),
            optimizer: new AiDotNet.Optimizers.AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AiDotNet.Models.Options.AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-3 }),
            options: new MobileNetV3Options { Variant = MobileNetV3Variant.Small, NumClasses = Classes });

    // One picture per class: noise around a channel that is bright for that class only.
    private static (Tensor<float> Images, Tensor<float> Labels) Batch(int side = Side)
    {
        var random = new Random(7);
        var images = new Tensor<float>(new[] { Classes, 3, side, side });
        var labels = new Tensor<float>(new[] { Classes, Classes });
        for (int b = 0; b < Classes; b++)
        {
            labels[b, b] = 1f;
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < side; y++)
                    for (int x = 0; x < side; x++)
                        images[b, c, y, x] = (float)(0.2 * random.NextDouble() + (b == c ? 0.8 : 0.0));
        }

        return (images, labels);
    }

    [Theory]
    [InlineData("MobileNetV3")]
    [InlineData("Capsule")]
    [InlineData("Residual")]
    [InlineData("Spiking")]
    [InlineData("Sparse")]
    public void Predict_GivesOneScorePerClass_ForABatchAndForOnePicture(string name)
    {
        using var network = Create(name);
        int side = SideOf(name);
        var (images, _) = Batch(side);
        var batch = network.Predict(images);
        Assert.Equal(new[] { Classes, Classes }, batch.Shape.ToArray());

        var single = network.Predict(images.Slice(axis: 0, start: 1, end: 2).Contiguous().Reshape(new[] { 3, side, side }));
        Assert.Equal(Classes, single.Length);
        for (int c = 0; c < Classes; c++) Assert.Equal(batch[1, c], single.ToArray()[c], 3);
    }

    [Theory]
    [InlineData("MobileNetV3")]
    [InlineData("Capsule")]
    [InlineData("Residual")]
    [InlineData("Spiking")]
    [InlineData("Sparse")]
    public void Train_LowersTheDefaultLoss(string name)
    {
        using var network = CreateForThreePictures(name);
        var (images, labels) = Batch(SideOf(name));
        network.Train(images, labels);
        double first = network.GetLastLoss(), last = first;
        for (int step = 0; step < 30; step++)
        {
            network.Train(images, labels);
            last = network.GetLastLoss();
            Assert.False(double.IsNaN(last) || double.IsInfinity(last), $"{name}: loss {last} at step {step + 1}.");
        }

        Assert.True(last < 0.9 * first, $"{name}: loss went from {first} to {last}.");
    }

    [Theory]
    [InlineData("Residual")]
    [InlineData("Spiking")]
    [InlineData("Sparse")]
    public void Train_OnOnePicture_IsTrainingOnABatchOfOne(string name)
    {
        using var single = Create(name);
        using var batched = Create(name);
        var picture = Batch().Images.Slice(axis: 0, start: 0, end: 1).Contiguous();
        single.Predict(picture);
        batched.Predict(picture);
        batched.SetParameters(single.GetParameters());
        var before = single.GetParameters().ToArray();

        single.Train(picture.Reshape(new[] { 3, Side, Side }), new Tensor<float>(new[] { Classes }, new Vector<float>(new[] { 1f, 0f, 0f })));
        batched.Train(picture, new Tensor<float>(new[] { 1, Classes }, new Vector<float>(new[] { 1f, 0f, 0f })));

        var after = single.GetParameters().ToArray();
        var expected = batched.GetParameters().ToArray();
        Assert.NotEqual(before, after);
        Assert.Equal(expected.Length, after.Length);
        for (int i = 0; i < after.Length; i++)
            Assert.True(Math.Abs(expected[i] - after[i]) <= 1e-5f, $"{name}: parameter {i} is {after[i]}, expected {expected[i]}.");
    }

    /// <summary>The default networks against the same networks in PyTorch
    /// (tools/reference-data/picture_classifiers_reference.py): the output, the default loss, and that loss after one step
    /// of gradient descent.</summary>
    [Theory]
    [InlineData("Residual")]
    [InlineData("Spiking")]
    [InlineData("Sparse")]
    public void DefaultNetwork_MatchesPyTorch(string name)
    {
        const int side = 8, batch = 2;
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "NeuralNetworks", "ReferenceData", "picture_classifiers_reference.json");
        var reference = JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty(name);
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageClassification,
            inputHeight: side, inputWidth: side, inputDepth: 3, outputSize: Classes);
        using NeuralNetworkBase<double> network = name switch
        {
            "Residual" => new ResidualNeuralNetwork<double>(architecture),
            "Spiking" => new SpikingNeuralNetwork<double>(architecture, vectorActivation: null),
            _ => new SparseNeuralNetwork<double>(architecture, options: new SparseNeuralNetworkOptions { Sparsity = 0 }),
        };
        var images = new Tensor<double>(new[] { batch, 3, side, side });
        for (int i = 0; i < images.Length; i++) images[i] = 0.5 + 0.5 * Math.Sin(0.37 * Math.Pow(i, 1.5));
        var labels = new Tensor<double>(new[] { batch, Classes });
        labels[0, 0] = labels[1, 2] = 1.0;

        network.Predict(images);
        var shapes = reference.GetProperty("shapes").EnumerateArray().Select(e => e.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        // The trained tensors in layer order; the parameter chunks also hold running statistics and other state.
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(network.Layers).ToArray();
        string wanted = string.Join(" ", shapes.Select(e => string.Join("x", e)));
        string found = string.Join(" ", parameters.Select(e => string.Join("x", e.Shape.ToArray())));
        Assert.True(wanted == found, $"{name}: expected parameters {wanted}, found {found}.");
        for (int p = 0; p < parameters.Length; p++)
        {
            var weights = Weights(shapes[p], p).ToArray();
            if (parameters[p] is SparseTensor<double> full)
            {
                Assert.Equal(weights.Length, full.Values.Length); // Sparsity 0: every weight is there.
                // SparseTensor.Values hands out a copy; the values themselves are in DataVector, in the same order.
                var stored = full.DataVector.AsWritableSpan();
                int[] rows = full.RowIndices, columns = full.ColumnIndices;
                for (int i = 0; i < weights.Length; i++) stored[i] = weights[rows[i] * shapes[p][1] + columns[i]];
                full.IncrementVersion();
            }
            else
            {
                for (int i = 0; i < weights.Length; i++) parameters[p][i] = weights[i];
            }

            AiDotNetEngine.Current.InvalidatePersistentTensor(parameters[p]);
        }

        var expected = reference.GetProperty("output").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        var predicted = network.Predict(images).ToArray();
        Assert.Equal(expected.Length, predicted.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], predicted[i], 9);

        network.SetTrainingMode(false);
        var lossFunction = (LossFunctionBase<double>)network.DefaultLossFunction;
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var loss = lossFunction.ComputeTapeLoss(Forward(), labels);
            Assert.Equal(reference.GetProperty("loss").GetDouble(), loss[0], 9);
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }

        foreach (var parameter in parameters)
        {
            var gradient = gradients[parameter];
            if (parameter is SparseTensor<double> sparse)
            {
                var stored = sparse.DataVector.AsWritableSpan();
                int[] rows = sparse.RowIndices, columns = sparse.ColumnIndices;
                for (int i = 0; i < rows.Length; i++) stored[i] -= 0.001 * gradient[rows[i], columns[i]];
                sparse.IncrementVersion();
            }
            else
            {
                for (int i = 0; i < parameter.Length; i++) parameter[i] -= 0.001 * gradient[i];
            }

            AiDotNetEngine.Current.InvalidatePersistentTensor(parameter);
        }

        using (new NoGradScope<double>())
            Assert.Equal(reference.GetProperty("loss_after_step").GetDouble(), lossFunction.ComputeTapeLoss(Forward(), labels)[0], 9);

        Tensor<double> Forward()
        {
            var x = images;
            foreach (var layer in network.Layers) x = layer.Forward(x);
            return x;
        }
    }

    // Parameter tensor number `index` of the reference script's `fill`.
    private static IEnumerable<double> Weights(int[] shape, int index)
    {
        int length = shape.Aggregate(1, (a, b) => a * b);
        return Enumerable.Range(0, length).Select(i => Math.Sin(index + 1.3 * Math.Pow(i, 1.2)))
            .Select(wave => shape.Length == 1 ? 0.3 + 0.2 * wave : wave * 8 / Math.Sqrt(length));
    }

    /// <summary>The classifier of torchvision's mobilenet_v3 ends in nn.Linear and trains with CrossEntropyLoss, which
    /// takes raw scores.</summary>
    [Fact(Timeout = 120000)]
    public async Task MobileNetV3_DefaultLossReadsRawScores()
    {
        await Task.Yield();
        using var network = MobileNetV3Network<float>.MobileNetV3Small(Classes);
        Assert.IsType<CrossEntropyWithLogitsLoss<float>>(network.DefaultLossFunction);
    }

    /// <summary>Pictures of 64 pixels and more start with the paper's ImageNet stem (He et al. 2016, Table 1).</summary>
    [Fact(Timeout = 120000)]
    public async Task ResidualNeuralNetwork_ClassifiesLargerPictures()
    {
        await Task.Yield();
        using var network = new ResidualNeuralNetwork<float>(Pictures(64));
        var scores = network.Predict(Batch(64).Images);
        Assert.Equal(new[] { Classes, Classes }, scores.Shape.ToArray());
        for (int b = 0; b < Classes; b++)
            Assert.Equal(1.0, scores[b, 0] + scores[b, 1] + scores[b, 2], 4);
    }

    /// <summary>A softmax over one class is always 1, so its cross-entropy is always 0 and nothing would be learned.</summary>
    [Fact(Timeout = 120000)]
    public async Task SoftmaxSegmenters_RefuseOneClass()
    {
        await Task.Yield();
        var refused = Assert.Throws<ArgumentException>(
            () => new SegNeXt<float>(Pictures(), options: new SegNeXtOptions { NumClasses = 1 }));
        Assert.Contains("NumClasses", refused.Message);
        Assert.Throws<ArgumentException>(() => new PIDNetOptions { NumClasses = 1 }.Validate());
        Assert.Contains("NumClasses", Assert.Throws<ArgumentException>(
            () => new AiDotNet.ComputerVision.Segmentation.Mamba.VisionMamba<float>(Pictures(), options: new VisionMambaOptions { NumClasses = 1 })).Message);
        new SegNeXtOptions { NumClasses = 2 }.Validate();
    }

    /// <summary>A 3D convolution starts with the same weights whichever way its ReLU was given.</summary>
    [Fact(Timeout = 120000)]
    public async Task Conv3D_StartsTheSame_WithEitherKindOfReLU()
    {
        await Task.Yield();
        double[] Start(Conv3DLayer<double> layer)
        {
            layer.RandomSeed = 3;
            layer.Forward(new Tensor<double>(new[] { 1, 2, 4, 4, 4 }));
            return TapeTrainingStep<double>.CollectParameters(new ILayer<double>[] { layer }, structureVersion: -1)[0].ToArray();
        }

        var scalar = Start(new Conv3DLayer<double>(4, 3, 1, 1, (IActivationFunction<double>)new ReLUActivation<double>()));
        Assert.Equal(scalar, Start(new Conv3DLayer<double>(4, 3, 1, 1, (IVectorActivationFunction<double>)new ReLUActivation<double>())));

        // The uniform distribution of variance 2 / fan_in reaches sqrt(6 / fan_in); without the gain it ends at sqrt(3 / fan_in).
        double limit = Math.Sqrt(6.0 / (2 * 27));
        Assert.InRange(scalar.Max(value => Math.Abs(value)), 0.9 * limit, limit);
    }
}
