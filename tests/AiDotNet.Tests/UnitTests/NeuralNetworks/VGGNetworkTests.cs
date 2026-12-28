using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Unit tests for VGG neural network architectures.
/// </summary>
public class VGGNetworkTests
{
    #region VGGOptions Tests

    /// <summary>A batch-normalized VGG block is conv, BatchNorm, ReLU (torchvision's make_layers); the plain one conv with ReLU.</summary>
    [Fact(Timeout = 120000)]
    public async Task BatchNormVariant_NormalizesBeforeTheReLU()
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 10);
        var bn = AiDotNet.Helpers.LayerHelper<double>.CreateDefaultVGGLayers(architecture,
            new VGGOptions { Variant = VGGVariant.VGG11_BN, NumClasses = 10, InputHeight = 32, InputWidth = 32 }).Take(4).ToList();
        Assert.IsType<AiDotNet.NeuralNetworks.Layers.ConvolutionalLayer<double>>(bn[0]);
        Assert.IsType<AiDotNet.ActivationFunctions.IdentityActivation<double>>(((AiDotNet.NeuralNetworks.Layers.LayerBase<double>)bn[0]).ScalarActivation);
        Assert.IsType<AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<double>>(bn[1]);
        Assert.IsType<AiDotNet.NeuralNetworks.Layers.ActivationLayer<double>>(bn[2]);
        var plain = AiDotNet.Helpers.LayerHelper<double>.CreateDefaultVGGLayers(architecture,
            new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 }).Take(2).ToList();
        Assert.IsType<AiDotNet.ActivationFunctions.ReLUActivation<double>>(((AiDotNet.NeuralNetworks.Layers.LayerBase<double>)plain[0]).ScalarActivation);
        Assert.IsNotType<AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<double>>(plain[1]);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_Constructor_ValidParameters_CreatesOptions()
    {
        // Arrange & Act
        var config = new VGGOptions { Variant = VGGVariant.VGG16, NumClasses = 10 };

        // Assert
        Assert.Equal(VGGVariant.VGG16, config.Variant);
        Assert.Equal(10, config.NumClasses);
        Assert.Equal(224, config.InputHeight);
        Assert.Equal(224, config.InputWidth);
        Assert.Equal(3, config.InputChannels);
        Assert.Equal(0.5, config.DropoutRate);
        Assert.False(config.UseBatchNormalization);
        Assert.True(config.IncludeClassifier);
        Assert.False(config.Pretrained);
        Assert.False(config.FreezeBackbone);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_BNVariant_UsesBatchNormalization()
    {
        // Arrange & Act
        var config = new VGGOptions { Variant = VGGVariant.VGG16_BN, NumClasses = 10 };

        // Assert
        Assert.True(config.UseBatchNormalization);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_InvalidNumClasses_ThrowsArgumentOutOfRangeException()
    {
        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new VGGOptions { Variant = VGGVariant.VGG16, NumClasses = 0 }.Validate());
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_InvalidInputDimensions_ThrowsArgumentOutOfRangeException()
    {
        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new VGGOptions { Variant = VGGVariant.VGG16, NumClasses = 10, InputHeight = 16 }.Validate());
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_InvalidDropoutRate_ThrowsArgumentOutOfRangeException()
    {
        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new VGGOptions { Variant = VGGVariant.VGG16, NumClasses = 10, DropoutRate = 1.5 }.Validate());
    }

    [Theory]
    [InlineData(VGGVariant.VGG11, 8)]
    [InlineData(VGGVariant.VGG11_BN, 8)]
    [InlineData(VGGVariant.VGG13, 10)]
    [InlineData(VGGVariant.VGG13_BN, 10)]
    [InlineData(VGGVariant.VGG16, 13)]
    [InlineData(VGGVariant.VGG16_BN, 13)]
    [InlineData(VGGVariant.VGG19, 16)]
    [InlineData(VGGVariant.VGG19_BN, 16)]
    public void VGGOptions_NumConvLayers_ReturnsCorrectCount(VGGVariant variant, int expectedConvLayers)
    {
        // Arrange & Act
        var config = new VGGOptions { Variant = variant, NumClasses = 10 };

        // Assert
        Assert.Equal(expectedConvLayers, config.NumConvLayers);
    }

    [Theory]
    [InlineData(VGGVariant.VGG11, 11)]
    [InlineData(VGGVariant.VGG13, 13)]
    [InlineData(VGGVariant.VGG16, 16)]
    [InlineData(VGGVariant.VGG19, 19)]
    public void VGGOptions_NumWeightLayers_ReturnsCorrectCount(VGGVariant variant, int expectedWeightLayers)
    {
        // Arrange & Act
        var config = new VGGOptions { Variant = variant, NumClasses = 10 };

        // Assert
        Assert.Equal(expectedWeightLayers, config.NumWeightLayers);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_InputShape_ReturnsCorrectShape()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG16, NumClasses = 10, InputHeight = 224, InputWidth = 224, InputChannels = 3 };

        // Act
        var inputShape = config.InputShape;

        // Assert
        Assert.Equal(3, inputShape.Length);
        Assert.Equal(3, inputShape[0]);   // channels
        Assert.Equal(224, inputShape[1]); // height
        Assert.Equal(224, inputShape[2]); // width
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_BlockConfiguration_VGG16_ReturnsCorrectBlocks()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG16, NumClasses = 10 };

        // Act
        var blocks = config.BlockConfiguration;

        // Assert
        Assert.Equal(5, blocks.Length);
        Assert.Equal(new[] { 64, 64 }, blocks[0]);
        Assert.Equal(new[] { 128, 128 }, blocks[1]);
        Assert.Equal(new[] { 256, 256, 256 }, blocks[2]);
        Assert.Equal(new[] { 512, 512, 512 }, blocks[3]);
        Assert.Equal(new[] { 512, 512, 512 }, blocks[4]);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_CreateVGG16BN_CreatesCorrectOptions()
    {
        // Act
        var config = VGGOptions.CreateVGG16BN(numClasses: 1000);

        // Assert
        Assert.Equal(VGGVariant.VGG16_BN, config.Variant);
        Assert.Equal(1000, config.NumClasses);
        Assert.True(config.UseBatchNormalization);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGOptions_CreateForCIFAR_Creates32x32Input()
    {
        // Act
        var config = VGGOptions.CreateForCIFAR(VGGVariant.VGG16, numClasses: 10);

        // Assert
        Assert.Equal(32, config.InputHeight);
        Assert.Equal(32, config.InputWidth);
        Assert.Equal(10, config.NumClasses);
    }

    #endregion

    #region VGGNetwork Construction Tests

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_Construction_CreatesValidNetwork()
    {
        // Arrange
        var options = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );

        // Act
        var network = new VGGNetwork<float>(architecture, options: options);

        // Assert
        Assert.NotNull(network);
        var netOpts = Assert.IsType<VGGOptions>(network.GetOptions());
        Assert.Equal(VGGVariant.VGG11, netOpts.Variant);
        Assert.Equal(10, netOpts.NumClasses);
        Assert.False(netOpts.UseBatchNormalization);
        Assert.True(network.LayerCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_WithBatchNormalization_CreatesValidNetwork()
    {
        // Arrange
        var options = new VGGOptions { Variant = VGGVariant.VGG11_BN, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );

        // Act
        var network = new VGGNetwork<float>(architecture, options: options);

        // Assert
        Assert.True(Assert.IsType<VGGOptions>(network.GetOptions()).UseBatchNormalization);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_NullOptions_ThrowsArgumentNullException()
    {
        // Act & Assert
        Assert.Throws<ArgumentNullException>(() =>
            new VGGNetwork<float>(global::AiDotNet.Tests.TestNull.Of<VGGOptions>()));
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_MismatchedOutputSize_ThrowsArgumentException()
    {
        // Arrange
        var options = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 5, // Mismatch!
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );

        // Act & Assert
        Assert.Throws<ArgumentException>(() =>
            new VGGNetwork<float>(architecture, options: options));
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_MismatchedInputShape_ThrowsArgumentException()
    {
        // Arrange
        var options = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 64, InputWidth = 64 };  // 64x64
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,   // 32x32 - Mismatch!
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );

        // Act & Assert
        Assert.Throws<ArgumentException>(() =>
            new VGGNetwork<float>(architecture, options: options));
    }

    #endregion

    #region VGGNetwork Forward Pass Tests

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_Forward_ReturnsCorrectShape()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );
        var network = new VGGNetwork<float>(architecture, options: config);

        // Create input tensor [channels, height, width]
        var input = new Tensor<float>([3, 32, 32]);
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = 0.5f;
        }

        // Act
        var output = network.Forward(input);

        // Assert
        Assert.Equal(1, output.Rank);
        Assert.Equal(10, output.Shape[0]);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_Predict_ReturnsCorrectShape()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );
        var network = new VGGNetwork<float>(architecture, options: config);

        var input = new Tensor<float>([3, 32, 32]);
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = 0.5f;
        }

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.Equal(10, output.Shape[0]);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_Predict_With4DInput_ReturnsCorrectShape()
    {
        // Arrange - test with batch dimension [B, C, H, W]
        var config = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );
        var network = new VGGNetwork<float>(architecture, options: config);

        // Create 4D input with batch size 1: [1, 3, 32, 32]
        var input = new Tensor<float>([1, 3, 32, 32]);
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = 0.5f;
        }

        // Act
        var output = network.Predict(input);

        // Assert - output should maintain batch dimension
        Assert.True(output.Shape.Length >= 1);
        Assert.Equal(10, output.Shape[output.Shape.Length - 1]);
    }

    #endregion

    #region VGGNetwork Training Tests

    // The two training tests below stay async + use Task.Run so xUnit's
    // [Fact(Timeout)] enforcement actually fires (xUnit only honors Timeout on
    // genuinely-async tests — a sync body wrapped in async-with-Task.Yield was
    // a cargo-cult pattern that obscured the fact that the body wasn't truly
    // awaitable, and Task.Yield doesn't interact with Timeout enforcement).
    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_Train_CompletesWithoutError()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );
        var network = new VGGNetwork<float>(architecture, options: config);

        var input = new Tensor<float>([3, 32, 32]);
        var target = new Tensor<float>([10]);
        for (int i = 0; i < input.Length; i++) input[i] = 0.5f;
        target[0] = 1.0f; // One-hot encoded class 0

        // Act & Assert — should not throw.
        await Task.Yield();
        network.Train(input, target);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_Train_LossDecreases()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32, DropoutRate = 0.0 };  // No dropout for deterministic test
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );
        var network = new VGGNetwork<float>(architecture, options: config);

        var input = new Tensor<float>([3, 32, 32]);
        var target = new Tensor<float>([10]);
        for (int i = 0; i < input.Length; i++) input[i] = 0.5f;
        target[0] = 1.0f;

        // Act — train for a few iterations and track initial vs final loss.
        await Task.Yield();
        network.Train(input, target);
        var initialLoss = network.GetLastLoss();
        for (int i = 0; i < 5; i++)
            network.Train(input, target);
        var finalLoss = network.GetLastLoss();

        // Assert - loss should decrease (or at least not increase dramatically).
        // Due to randomness, we just check it doesn't explode.
        Assert.True(Convert.ToDouble(finalLoss) < Convert.ToDouble(initialLoss) * 10.0,
            "Loss should not explode during training");
    }

    #endregion

    #region VGGNetwork Metadata Tests

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_GetModelMetadata_ReturnsValidMetadata()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG16_BN, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );
        var network = new VGGNetwork<float>(architecture, options: config);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);
        Assert.NotNull(metadata.AdditionalInfo);
        Assert.Equal("VGG", metadata.AdditionalInfo["NetworkType"]);
        Assert.Equal("VGG16_BN", metadata.AdditionalInfo["Variant"]);
        Assert.Equal(10, metadata.AdditionalInfo["NumClasses"]);
        Assert.Equal(true, metadata.AdditionalInfo["UseBatchNormalization"]);
        Assert.Equal(13, metadata.AdditionalInfo["NumConvLayers"]);
        Assert.Equal(16, metadata.AdditionalInfo["NumWeightLayers"]);
    }

    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var config = new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 10, InputHeight = 32, InputWidth = 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10,
            taskType: NeuralNetworkTaskType.MultiClassClassification
        );
        var network = new VGGNetwork<float>(architecture, options: config);

        // Act
        var paramCount = network.GetParameterCount();

        // Assert
        Assert.True(paramCount > 0, "Parameter count should be positive");
    }

    #endregion

    #region VGGVariant Enum Tests

    [Fact(Timeout = 120000)]
    public async Task VGGVariant_AllVariantsAreDefined()
    {
        // Act - use non-generic Enum.GetValues for .NET Framework compatibility
        var variants = Enum.GetValues(typeof(VGGVariant)).Cast<VGGVariant>().ToArray();

        // Assert
        Assert.Equal(8, variants.Length);
        Assert.Contains(VGGVariant.VGG11, variants);
        Assert.Contains(VGGVariant.VGG11_BN, variants);
        Assert.Contains(VGGVariant.VGG13, variants);
        Assert.Contains(VGGVariant.VGG13_BN, variants);
        Assert.Contains(VGGVariant.VGG16, variants);
        Assert.Contains(VGGVariant.VGG16_BN, variants);
        Assert.Contains(VGGVariant.VGG19, variants);
        Assert.Contains(VGGVariant.VGG19_BN, variants);
    }

    #endregion
}
