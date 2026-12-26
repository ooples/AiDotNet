using AiDotNet.ComputerVision.Segmentation.Efficient;
using VisionMambaOptions = AiDotNet.ComputerVision.Segmentation.Mamba.VisionMambaOptions;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Networks built with their defaults classify and learn 32x32 RGB pictures, one at a time and in batches.
/// </summary>
public class PictureClassifierTests
{
    private const int Classes = 3;
    private const int Side = 32;

    private static NeuralNetworkArchitecture<float> Pictures(int side = Side) => new(
        inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.ImageClassification,
        inputHeight: side, inputWidth: side, inputDepth: 3, outputSize: Classes);

    private static MobileNetV3Configuration SmallMobileNet
        => new(MobileNetV3Variant.Small, Classes, inputHeight: Side, inputWidth: Side);

    private static NeuralNetworkBase<float> Create(string name) => name switch
    {
        "MobileNetV3" => new MobileNetV3Network<float>(Pictures(), SmallMobileNet),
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
        var (images, _) = Batch();
        var batch = network.Predict(images);
        Assert.Equal(new[] { Classes, Classes }, batch.Shape.ToArray());

        var single = network.Predict(images.Slice(axis: 0, start: 1, end: 2).Contiguous().Reshape(new[] { 3, Side, Side }));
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
        using var network = Create(name);
        var (images, labels) = Batch();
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

    /// <summary>The classifier of torchvision's mobilenet_v3 ends in nn.Linear and trains with CrossEntropyLoss, which
    /// takes raw scores.</summary>
    [Theory]
    [InlineData(NeuralNetworkTaskType.ImageClassification)]
    [InlineData(NeuralNetworkTaskType.MultiClassClassification)]
    public void MobileNetV3_DefaultLossReadsRawScores(NeuralNetworkTaskType task)
    {
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional, taskType: task,
            inputHeight: Side, inputWidth: Side, inputDepth: 3, outputSize: Classes);
        using var network = new MobileNetV3Network<float>(architecture, SmallMobileNet);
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
        Assert.Throws<ArgumentException>(() => new VisionMambaOptions { NumClasses = 1 }.Validate());
        new SegNeXtOptions { NumClasses = 2 }.Validate();
    }
}
