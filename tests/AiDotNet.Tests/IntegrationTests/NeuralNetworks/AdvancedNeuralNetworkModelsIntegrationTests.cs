using AiDotNet.ActivationFunctions;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Integration tests for advanced neural network models.
/// Tests Transformer, LSTMNeuralNetwork, GRUNeuralNetwork, and other specialized networks.
/// </summary>
public class AdvancedNeuralNetworkModelsIntegrationTests
{
    private const float Tolerance = 1e-5f;

    #region Helper Methods

    /// <summary>
    /// Creates random input tensor with specified shape.
    /// </summary>
    private static Tensor<float> CreateRandomTensor(int[] shape, int seed = 42)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var length = 1;
        foreach (var dim in shape) length *= dim;
        var flatData = new float[length];
        for (int i = 0; i < flatData.Length; i++)
        {
            flatData[i] = (float)(random.NextDouble() * 2 - 1);
        }
        return new Tensor<float>(flatData, shape);
    }

    /// <summary>
    /// Creates 2D sequence input [seqLen, features].
    /// </summary>
    private static Tensor<float> CreateSequenceInput(int seqLen, int features, int seed = 42)
    {
        return CreateRandomTensor([seqLen, features], seed);
    }

    /// <summary>
    /// Creates a tensor with random integer token indices suitable for embedding layers.
    /// Values are in range [0, vocabularySize).
    /// </summary>
    private static Tensor<float> CreateTokenIndices(int length, int vocabularySize, int seed = 42)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var flatData = new float[length];
        for (int i = 0; i < length; i++)
        {
            flatData[i] = random.Next(0, vocabularySize);
        }
        return new Tensor<float>(flatData, [length]);
    }

    /// <summary>
    /// Checks if tensor has any non-zero values.
    /// </summary>
    private static bool HasNonZeroValues(Tensor<float> tensor, float tolerance = 1e-6f)
    {
        for (int i = 0; i < tensor.Length; i++)
        {
            if (Math.Abs(tensor[i]) > tolerance)
                return true;
        }
        return false;
    }

    /// <summary>
    /// Creates one-hot encoded labels vector.
    /// </summary>
    private static Tensor<float> CreateOneHotLabel(int numClasses, int classIndex)
    {
        var labels = new float[numClasses];
        labels[classIndex] = 1f;
        return new Tensor<float>(labels, [numClasses]);
    }

    #endregion

    #region Transformer Tests

    [Fact(Timeout = 120000)]
    public async Task Transformer_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new TransformerArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            numEncoderLayers: 2,
            numDecoderLayers: 0,
            numHeads: 4,
            modelDimension: 64,
            feedForwardDimension: 128,
            inputSize: 32,
            outputSize: 10,
            maxSequenceLength: 16);

        var network = new Transformer<float>(architecture);
        var input = CreateSequenceInput(16, 32);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task Transformer_Forward_ProducesNonZeroOutput()
    {
        // Arrange
        var architecture = new TransformerArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            numEncoderLayers: 1,
            numDecoderLayers: 0,
            numHeads: 2,
            modelDimension: 32,
            feedForwardDimension: 64,
            inputSize: 16,
            outputSize: 8,
            maxSequenceLength: 8);

        var network = new Transformer<float>(architecture);
        var input = CreateSequenceInput(8, 16);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        bool hasNonZero = false;
        for (int i = 0; i < output.Length; i++)
        {
            if (Math.Abs(output[i]) > Tolerance)
            {
                hasNonZero = true;
                break;
            }
        }
        Assert.True(hasNonZero, "Output should have non-zero values");
    }

    [Fact(Timeout = 120000)]
    public async Task Transformer_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new TransformerArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            numEncoderLayers: 2,
            numDecoderLayers: 0,
            numHeads: 4,
            modelDimension: 64,
            feedForwardDimension: 128,
            inputSize: 32,
            outputSize: 8,
            maxSequenceLength: 16);

        var network = new Transformer<float>(architecture);

        // Act
        var paramCount = network.GetParameterCount();

        // Assert
        Assert.True(paramCount > 0, "Parameter count should be positive");
    }

    [Fact(Timeout = 120000)]
    public async Task Transformer_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new TransformerArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            numEncoderLayers: 1,
            numDecoderLayers: 0,
            numHeads: 2,
            modelDimension: 32,
            feedForwardDimension: 64,
            inputSize: 16,
            outputSize: 5,
            maxSequenceLength: 8);

        var network = new Transformer<float>(architecture);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region LSTMNeuralNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task LSTMNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 10,  // sequence length
            inputWidth: 8,    // features
            outputSize: 4);

        var network = new LSTMNeuralNetwork<float>(architecture, lossFunction: null, outputActivation: null);
        var input = CreateSequenceInput(10, 8);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task LSTMNeuralNetwork_Forward_ProducesNonZeroOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 6,
            outputSize: 3);

        var network = new LSTMNeuralNetwork<float>(architecture, lossFunction: null, outputActivation: null);
        var input = CreateSequenceInput(8, 6);

        // The LSTM layer is lazy-input (PyTorch-style): its gate weights are
        // allocated on the first forward, which resolves the input feature count.
        // Warm up once so the diagnostic block below (which reads WeightsFi /
        // BiasI and does a manual matmul) sees materialized weights instead of
        // the [0, 0] lazy placeholders.
        network.Predict(input);

        // Debug: Print layer structure and trace forward pass
        var debugOutput = new System.Text.StringBuilder();
        debugOutput.AppendLine($"Input shape: [{string.Join(", ", input.Shape.ToArray())}]");
        debugOutput.AppendLine($"Input has non-zero: {HasNonZeroValues(input)}");
        debugOutput.AppendLine($"Number of layers: {network.Layers.Count}");

        var current = input;
        for (int i = 0; i < network.Layers.Count; i++)
        {
            var layer = network.Layers[i];
            debugOutput.AppendLine($"Layer {i}: {layer.GetType().Name}");
            debugOutput.AppendLine($"  Input shape: [{string.Join(", ", current.Shape.ToArray())}]");

            // Check LSTM layer weights before forward
            if (layer is AiDotNet.NeuralNetworks.Layers.LSTMLayer<float> lstmLayer)
            {
                debugOutput.AppendLine($"  LSTM WeightsFi has non-zero: {HasNonZeroValues(lstmLayer.WeightsFi)} (shape: [{string.Join(", ", lstmLayer.WeightsFi.Shape.ToArray())}])");
                debugOutput.AppendLine($"  LSTM WeightsIi has non-zero: {HasNonZeroValues(lstmLayer.WeightsIi)}");
                debugOutput.AppendLine($"  LSTM WeightsCi has non-zero: {HasNonZeroValues(lstmLayer.WeightsCi)}");
                debugOutput.AppendLine($"  LSTM WeightsOi has non-zero: {HasNonZeroValues(lstmLayer.WeightsOi)}");
                debugOutput.AppendLine($"  LSTM WeightsFh has non-zero: {HasNonZeroValues(lstmLayer.WeightsFh)} (shape: [{string.Join(", ", lstmLayer.WeightsFh.Shape.ToArray())}])");
                debugOutput.AppendLine($"  LSTM WeightsIh has non-zero: {HasNonZeroValues(lstmLayer.WeightsIh)}");
                debugOutput.AppendLine($"  LSTM WeightsCh has non-zero: {HasNonZeroValues(lstmLayer.WeightsCh)}");
                debugOutput.AppendLine($"  LSTM WeightsOh has non-zero: {HasNonZeroValues(lstmLayer.WeightsOh)}");
                debugOutput.AppendLine($"  LSTM BiasF has non-zero: {HasNonZeroValues(lstmLayer.BiasF)}");
                debugOutput.AppendLine($"  LSTM BiasI has non-zero: {HasNonZeroValues(lstmLayer.BiasI)}");
                debugOutput.AppendLine($"  LSTM BiasC has non-zero: {HasNonZeroValues(lstmLayer.BiasC)}");
                debugOutput.AppendLine($"  LSTM BiasO has non-zero: {HasNonZeroValues(lstmLayer.BiasO)}");

                // Test slice and matmul directly
                debugOutput.AppendLine($"  current shape: [{string.Join(", ", current.Shape.ToArray())}]");
                debugOutput.AppendLine($"  current has non-zero: {HasNonZeroValues(current)}");
                debugOutput.AppendLine($"  current[0-5]: [{current[0]}, {current[1]}, {current[2]}, {current[3]}, {current[4]}, {current[5]}]");

                var input3D = current.Reshape(new[] { 1, current.Shape[0], current.Shape[1] });
                debugOutput.AppendLine($"  input3D shape: [{string.Join(", ", input3D.Shape.ToArray())}]");
                debugOutput.AppendLine($"  input3D has non-zero: {HasNonZeroValues(input3D)}");
                debugOutput.AppendLine($"  input3D Data[0-5]: [{input3D[0]}, {input3D[1]}, {input3D[2]}, {input3D[3]}, {input3D[4]}, {input3D[5]}]");

                var xt = input3D.GetSliceAlongDimension(0, 1);
                debugOutput.AppendLine($"  Slice xt shape: [{string.Join(", ", xt.Shape.ToArray())}]");
                debugOutput.AppendLine($"  Slice xt has non-zero: {HasNonZeroValues(xt)}");
                debugOutput.AppendLine($"  Slice xt Data[0-5]: [{xt[0]}, {xt[1]}, {xt[2]}, {xt[3]}, {xt[4]}, {xt[5]}]");

                // Transpose weight and test matmul
                var engine = new AiDotNet.Tensors.Engines.CpuEngine();
                var WfiT = engine.TensorTranspose(lstmLayer.WeightsFi);
                debugOutput.AppendLine($"  WfiT shape: [{string.Join(", ", WfiT.Shape.ToArray())}]");
                debugOutput.AppendLine($"  WfiT has non-zero: {HasNonZeroValues(WfiT)}");

                // Test matrix multiplication
                var matmulResult = engine.TensorMatMul(xt, WfiT);
                debugOutput.AppendLine($"  MatMul result shape: [{string.Join(", ", matmulResult.Shape.ToArray())}]");
                debugOutput.AppendLine($"  MatMul result has non-zero: {HasNonZeroValues(matmulResult)}");
                if (!HasNonZeroValues(matmulResult))
                {
                    // Debug: show first few values from xt and WfiT
                    debugOutput.AppendLine($"  xt[0-4]: [{xt[0]}, {xt[1]}, {xt[2]}, {xt[3]}]");
                    debugOutput.AppendLine($"  WfiT[0,0-3]: [{WfiT[0, 0]}, {WfiT[0, 1]}, {WfiT[0, 2]}, {WfiT[0, 3]}]");
                }
            }

            current = layer.Forward(current);
            debugOutput.AppendLine($"  Output shape: [{string.Join(", ", current.Shape.ToArray())}]");
            debugOutput.AppendLine($"  Output has non-zero: {HasNonZeroValues(current)}");
        }

        var output = current;

        // Assert
        bool hasNonZero = false;
        for (int i = 0; i < output.Length; i++)
        {
            if (Math.Abs(output[i]) > Tolerance)
            {
                hasNonZero = true;
                break;
            }
        }
        Assert.True(hasNonZero, $"Output should have non-zero values\n\nDebug trace:\n{debugOutput}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task LSTMNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Medium,
            inputHeight: 16,
            inputWidth: 12,
            outputSize: 6);

        var network = new LSTMNeuralNetwork<float>(architecture, lossFunction: null, outputActivation: null);

        // Act
        var paramCount = network.GetParameterCount();

        // Assert
        Assert.True(paramCount > 0, "Parameter count should be positive");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task LSTMNeuralNetwork_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputHeight: 10,
            inputWidth: 8,
            outputSize: 5);

        var network = new LSTMNeuralNetwork<float>(architecture, lossFunction: null, outputActivation: null);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region GRUNeuralNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GRUNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 12,  // sequence length
            inputWidth: 10,   // features
            outputSize: 5);

        var network = new GRUNeuralNetwork<float>(architecture);
        var input = CreateSequenceInput(12, 10);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GRUNeuralNetwork_Forward_ProducesNonZeroOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 6,
            inputWidth: 4,
            outputSize: 2);

        var network = new GRUNeuralNetwork<float>(architecture);
        var input = CreateSequenceInput(6, 4);

        // Act
        var output = network.Predict(input);

        // Assert
        bool hasNonZero = false;
        for (int i = 0; i < output.Length; i++)
        {
            if (Math.Abs(output[i]) > Tolerance)
            {
                hasNonZero = true;
                break;
            }
        }
        Assert.True(hasNonZero, "Output should have non-zero values");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GRUNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Medium,
            inputHeight: 20,
            inputWidth: 16,
            outputSize: 8);

        var network = new GRUNeuralNetwork<float>(architecture);

        // Act
        var paramCount = network.GetParameterCount();

        // Assert
        Assert.True(paramCount > 0, "Parameter count should be positive");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GRUNeuralNetwork_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.BinaryClassification,
            complexity: NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 6,
            outputSize: 1);

        var network = new GRUNeuralNetwork<float>(architecture);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region ResidualNeuralNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ResidualNeuralNetwork_Predict_ProducesCorrectOutputShape()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputSize: 64,
            outputSize: 10);

        var network = new ResidualNeuralNetwork<float>(architecture);
        var input = CreateRandomTensor([64]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.Equal(10, output.Shape[^1]); // Last dimension is output classes
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ResidualNeuralNetwork_Forward_ProducesNonZeroOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 8);

        var network = new ResidualNeuralNetwork<float>(architecture);
        var input = CreateRandomTensor([32]);

        // Act
        var output = network.Predict(input);

        // Assert
        bool hasNonZero = false;
        for (int i = 0; i < output.Length; i++)
        {
            if (Math.Abs(output[i]) > Tolerance)
            {
                hasNonZero = true;
                break;
            }
        }
        Assert.True(hasNonZero, "Output should have non-zero values");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ResidualNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Deep,
            inputSize: 128,
            outputSize: 16);

        var network = new ResidualNeuralNetwork<float>(architecture);

        // Act
        var paramCount = network.GetParameterCount();

        // Assert
        Assert.True(paramCount > 0, "Parameter count should be positive");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ResidualNeuralNetwork_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputSize: 48,
            outputSize: 6);

        var network = new ResidualNeuralNetwork<float>(architecture);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region SiameseNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SiameseNetwork_Predict_ProducesOutput()
    {
        // Arrange - SiameseNeuralNetwork uses Transformer-based encoder by default
        var inputShape = new[] { 1, 32 }; // One sequence of 32 tokens
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: inputShape[0],
            inputWidth: inputShape[1],
            outputSize: 768);

        var network = new SiameseNeuralNetwork<float>(architecture);

        // SiameseNeuralNetwork expects [batchSize, seqLen] for simple embedding lookup
        var input = Tensor<float>.CreateRandom([1, 32]);
        for (int i = 0; i < input.Length; i++) input.SetFlat(i, (float)Math.Floor(input.GetFlat(i) * 100));

        // Act
        var result = network.Predict(input);

        // Assert
        Assert.NotNull(result);
        Assert.Equal(new[] { 1, 32, 768 }, result.Shape.ToArray());
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SiameseNetwork_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var inputShape = new[] { 1, 32 };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: inputShape[0],
            inputWidth: inputShape[1],
            outputSize: 768);

        var network = new SiameseNeuralNetwork<float>(architecture);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

        Assert.Equal("SiameseNeuralNetwork", metadata.Name);
    }

    #endregion

    #region RadialBasisFunctionNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task RadialBasisFunctionNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var network = new RadialBasisFunctionNetwork<float>(architecture);
        var input = CreateRandomTensor([16]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task RadialBasisFunctionNetwork_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Medium,
            inputSize: 24,
            outputSize: 6);

        var network = new RadialBasisFunctionNetwork<float>(architecture);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region EchoStateNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task EchoStateNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 10,
            inputWidth: 8,
            outputSize: 4);

        var network = new EchoStateNetwork<float>(architecture, reservoirSize: 50, lossFunction: null, reservoirInputScalarActivation: null);
        var input = CreateSequenceInput(10, 8);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task EchoStateNetwork_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 6,
            outputSize: 3);

        var network = new EchoStateNetwork<float>(architecture, reservoirSize: 50, lossFunction: null, reservoirInputScalarActivation: null);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region HopfieldNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HopfieldNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 16);

        var network = new HopfieldNetwork<float>(architecture, size: 16);
        var input = CreateRandomTensor([16]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HopfieldNetwork_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 32);

        var network = new HopfieldNetwork<float>(architecture, size: 32);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region SelfOrganizingMap Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SelfOrganizingMap_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 20,
            outputSize: 10);

        var network = new SelfOrganizingMap<float>(architecture);
        var input = CreateRandomTensor([20]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SelfOrganizingMap_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 24,
            outputSize: 12);

        var network = new SelfOrganizingMap<float>(architecture);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region ExtremeLearningMachine Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ExtremeLearningMachine_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 24,
            outputSize: 8);

        var network = new ExtremeLearningMachine<float>(architecture, hiddenLayerSize: 64);
        var input = CreateRandomTensor([24]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ExtremeLearningMachine_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputSize: 32,
            outputSize: 5);

        var network = new ExtremeLearningMachine<float>(architecture, hiddenLayerSize: 64);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region Integration Tests

    [Fact(Timeout = 120000)]
    public async Task SequenceNetworks_DifferentComplexities_ProduceOutput()
    {
        // Test LSTM and GRU with different complexity settings
        var complexities = new[]
        {
            NetworkComplexity.Simple,
            NetworkComplexity.Medium
        };

        foreach (var complexity in complexities)
        {
            // LSTM
            var lstmArch = new NeuralNetworkArchitecture<float>(
                inputType: InputType.TwoDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: complexity,
                inputHeight: 8,
                inputWidth: 6,
                outputSize: 4);

            var lstm = new LSTMNeuralNetwork<float>(lstmArch, lossFunction: null, outputActivation: null);
            var lstmInput = CreateSequenceInput(8, 6);
            var lstmOutput = lstm.Predict(lstmInput);
            Assert.NotNull(lstmOutput);

            // GRU
            var gruArch = new NeuralNetworkArchitecture<float>(
                inputType: InputType.TwoDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: complexity,
                inputHeight: 8,
                inputWidth: 6,
                outputSize: 4);

            var gru = new GRUNeuralNetwork<float>(gruArch);
            var gruInput = CreateSequenceInput(8, 6);
            var gruOutput = gru.Predict(gruInput);
            Assert.NotNull(gruOutput);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task DenseNetworks_DifferentTaskTypes_ProduceOutput()
    {
        // Test ResidualNeuralNetwork with different task types
        var taskTypes = new[]
        {
            NeuralNetworkTaskType.Regression,
            NeuralNetworkTaskType.BinaryClassification,
            NeuralNetworkTaskType.MultiClassClassification
        };

        foreach (var taskType in taskTypes)
        {
            var architecture = new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: taskType,
                complexity: NetworkComplexity.Simple,
                inputSize: 32,
                outputSize: taskType == NeuralNetworkTaskType.BinaryClassification ? 1 : 5);

            var network = new ResidualNeuralNetwork<float>(architecture);
            var input = CreateRandomTensor([32]);
            var output = network.Predict(input);

            Assert.NotNull(output);
        }
    }

    #endregion

    #region Autoencoder Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task Autoencoder_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 64);  // Output same as input for autoencoder

        var network = new Autoencoder<float>(architecture);
        var input = CreateRandomTensor([64]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.Equal(64, output.Length);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task Autoencoder_Predict_ProducesNonZeroOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 32);

        var network = new Autoencoder<float>(architecture);
        var input = CreateRandomTensor([32]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.True(HasNonZeroValues(output), "Output should have non-zero values");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task Autoencoder_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 64);

        var network = new Autoencoder<float>(architecture);

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task Autoencoder_GetModelMetadata_ReturnsValidData()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 64);

        var network = new Autoencoder<float>(architecture);

        // Act
        var metadata = network.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);
        Assert.NotNull(metadata.AdditionalInfo);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task Autoencoder_EncodedSize_IsPositive()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 128,
            outputSize: 128);

        var network = new Autoencoder<float>(architecture);

        // Act
        var encodedSize = network.EncodedSize;

        // Assert
        Assert.True(encodedSize > 0, "Encoded size should be positive");
        Assert.True(encodedSize < 128, "Encoded size should be smaller than input (compression)");
    }

    #endregion

    #region VariationalAutoencoder Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VariationalAutoencoder_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 64);

        var network = new VariationalAutoencoder<float>(architecture, latentSize: 16);
        var input = CreateRandomTensor([64]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.Equal(64, output.Length);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VariationalAutoencoder_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 64);

        var network = new VariationalAutoencoder<float>(architecture, latentSize: 16);

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VariationalAutoencoder_LatentSize_IsCorrect()
    {
        // Arrange
        int expectedLatentSize = 32;
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 128,
            outputSize: 128);

        var network = new VariationalAutoencoder<float>(architecture, latentSize: expectedLatentSize);

        // Act
        var actualLatentSize = network.LatentSize;

        // Assert
        Assert.Equal(expectedLatentSize, actualLatentSize);
    }

    #endregion

    #region Deep Belief Network Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DeepBeliefNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.BinaryClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var network = new DeepBeliefNetwork<float>(
            architecture,
            options: new DeepBeliefNetworkOptions { Epochs = 1, BatchSize = 32 });
        var input = CreateRandomTensor([64]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DeepBeliefNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.BinaryClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var network = new DeepBeliefNetwork<float>(
            architecture,
            options: new DeepBeliefNetworkOptions { Epochs = 1, BatchSize = 32 });

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Restricted Boltzmann Machine Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task RestrictedBoltzmannMachine_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 32);

        var network = new RestrictedBoltzmannMachine<float>(
            architecture,
            visibleSize: 64,
            hiddenSize: 32,
            scalarActivation: new SigmoidActivation<float>(),
            options: new RestrictedBoltzmannMachineOptions { CdSteps = 1 });
        var input = CreateRandomTensor([64]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task RestrictedBoltzmannMachine_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 32);

        var network = new RestrictedBoltzmannMachine<float>(
            architecture,
            visibleSize: 64,
            hiddenSize: 32,
            scalarActivation: new SigmoidActivation<float>(),
            options: new RestrictedBoltzmannMachineOptions { CdSteps = 1 });

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region CapsuleNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task CapsuleNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputHeight: 28,
            inputWidth: 28,
            inputDepth: 1,
            outputSize: 10);

        var network = new CapsuleNetwork<float>(architecture);
        var input = CreateRandomTensor([1, 28, 28]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task CapsuleNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputHeight: 28,
            inputWidth: 28,
            inputDepth: 1,
            outputSize: 10);

        var network = new CapsuleNetwork<float>(architecture);

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region DeepQNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DeepQNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 4);  // 4 actions

        var network = new DeepQNetwork<float>(architecture);
        var input = CreateRandomTensor([32]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DeepQNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 4);

        var network = new DeepQNetwork<float>(architecture);

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region LiquidStateMachine Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task LiquidStateMachine_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var network = new LiquidStateMachine<float>(
            architecture,
            reservoirSize: 64,
            options: new LiquidStateMachineOptions { SpectralRadius = 0.9, InputScaling = 0.1 });
        var input = CreateRandomTensor([16]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task LiquidStateMachine_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var network = new LiquidStateMachine<float>(
            architecture,
            reservoirSize: 64,
            options: new LiquidStateMachineOptions { SpectralRadius = 0.9, InputScaling = 0.1 });

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region SpikingNeuralNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SpikingNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 10);

        var network = new SpikingNeuralNetwork<float>(
            architecture,
            scalarActivation: new ReLUActivation<float>(),
            options: new SpikingNeuralNetworkOptions { TimeStep = 0.1, SimulationSteps = 100 });
        var input = CreateRandomTensor([32]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SpikingNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 10);

        var network = new SpikingNeuralNetwork<float>(
            architecture,
            scalarActivation: new ReLUActivation<float>(),
            options: new SpikingNeuralNetworkOptions { TimeStep = 0.1, SimulationSteps = 100 });

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region SparseNeuralNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SparseNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 10);

        var network = new SparseNeuralNetwork<float>(
            architecture,
            options: new SparseNeuralNetworkOptions { Sparsity = 0.5 });
        var input = CreateRandomTensor([64]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SparseNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 10);

        var network = new SparseNeuralNetwork<float>(
            architecture,
            options: new SparseNeuralNetworkOptions { Sparsity = 0.5 });

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region MemoryNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MemoryNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 10);

        var network = new MemoryNetwork<float>(
            architecture,
            memorySize: 64,
            embeddingSize: 32);
        // MemoryNetwork uses EmbeddingLayer which expects token indices
        // The vocabulary size is typically the inputSize (32)
        var input = CreateTokenIndices(length: 32, vocabularySize: 32);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MemoryNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 10);

        var network = new MemoryNetwork<float>(
            architecture,
            memorySize: 64,
            embeddingSize: 32);

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region MixtureOfExperts Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MixtureOfExpertsNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 10);

        var options = new MixtureOfExpertsOptions<float>
        {
            NumExperts = 4,
            TopK = 2,
            InputDim = 64,
            OutputDim = 10
        };

        var network = new MixtureOfExpertsNeuralNetwork<float>(options, architecture);
        var input = CreateRandomTensor([64]);

        // Act
        var output = network.Predict(input);

        // Assert
        Assert.NotNull(output);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MixtureOfExpertsNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 10);

        var options = new MixtureOfExpertsOptions<float>
        {
            NumExperts = 4,
            TopK = 2,
            InputDim = 64,
            OutputDim = 10
        };

        var network = new MixtureOfExpertsNeuralNetwork<float>(options, architecture);

        // Act
        int parameterCount = (int)network.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region GAN Model Tests

    [Fact(Timeout = 120000)]
    public async Task GenerativeAdversarialNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var gan = new GenerativeAdversarialNetwork<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            InputType.OneDimensional);

        var noiseInput = CreateRandomTensor([32]);

        // Act
        var output = gan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "GAN output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task GenerativeAdversarialNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var gan = new GenerativeAdversarialNetwork<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            InputType.OneDimensional);

        // Act
        var generatorParams = gan.Generator.GetParameterCount();
        var discriminatorParams = gan.Discriminator.GetParameterCount();

        // Assert
        Assert.True(generatorParams > 0, $"Generator parameter count should be > 0, got {generatorParams}");
        Assert.True(discriminatorParams > 0, $"Discriminator parameter count should be > 0, got {discriminatorParams}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DCGAN_Predict_ProducesOutput()
    {
        // Arrange - small image size for testing
        var dcgan = new DCGAN<float>(
            latentSize: 16,
            imageChannels: 1,
            imageHeight: 8,
            imageWidth: 8,
            options: new DCGANOptions { GeneratorChannels = 8, DiscriminatorChannels = 8 });

        // Per Radford et al. 2015 §3, DCGAN's generator input is the latent
        // noise vector of size `latentSize`. The generator's first Dense layer
        // projects [latentSize] → [generatorFeatureMaps*8, initialSize, initialSize]
        // internally; consumers feed only the latent vector. The previous test
        // body passed the post-projection feature-map shape [64, 4, 4] and was
        // rejected by the projection's input-shape contract.
        var noiseInput = CreateRandomTensor([16]); // [latentSize]

        // Act
        var output = dcgan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "DCGAN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DCGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var dcgan = new DCGAN<float>(
            latentSize: 16,
            imageChannels: 1,
            imageHeight: 8,
            imageWidth: 8,
            options: new DCGANOptions { GeneratorChannels = 8, DiscriminatorChannels = 8 });

        // Act
        var generatorParams = dcgan.Generator.GetParameterCount();
        var discriminatorParams = dcgan.Discriminator.GetParameterCount();

        // Assert
        Assert.True(generatorParams > 0, $"DCGAN generator parameter count should be > 0, got {generatorParams}");
        Assert.True(discriminatorParams > 0, $"DCGAN discriminator parameter count should be > 0, got {discriminatorParams}");
    }

    [Fact(Timeout = 120000)]
    public async Task WGAN_Predict_ProducesOutput()
    {
        // Arrange
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 64);

        var criticArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var wgan = new WGAN<float>(
            generatorArchitecture,
            criticArchitecture,
            InputType.OneDimensional);

        var noiseInput = CreateRandomTensor([32]);

        // Act
        var output = wgan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "WGAN output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task WGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 64);

        var criticArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var wgan = new WGAN<float>(
            generatorArchitecture,
            criticArchitecture,
            InputType.OneDimensional);

        // Act
        var generatorParams = wgan.Generator.GetParameterCount();
        var criticParams = wgan.Critic.GetParameterCount();

        // Assert
        Assert.True(generatorParams > 0, $"WGAN generator parameter count should be > 0, got {generatorParams}");
        Assert.True(criticParams > 0, $"WGAN critic parameter count should be > 0, got {criticParams}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ConditionalGAN_Predict_ProducesOutput()
    {
        // Arrange
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var cgan = new ConditionalGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            numConditionClasses: 10,
            InputType.OneDimensional);

        // The generator architecture's inputSize (32) is the FULL noise+condition width — Predict
        // takes the NOISE only (latentDim = 32 - 10 = 22) and appends the one-hot condition
        // internally (same convention as the parameterless ctor's 110 = 100 noise + 10 classes).
        var noiseInput = CreateRandomTensor([22]);

        // Act
        var output = cgan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Conditional GAN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ConditionalGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 1);

        var cgan = new ConditionalGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            numConditionClasses: 10,
            InputType.OneDimensional);

        // Act
        var generatorParams = cgan.Generator.GetParameterCount();
        var discriminatorParams = cgan.Discriminator.GetParameterCount();

        // Assert
        Assert.True(generatorParams > 0, $"Conditional GAN generator parameter count should be > 0, got {generatorParams}");
        Assert.True(discriminatorParams > 0, $"Conditional GAN discriminator parameter count should be > 0, got {discriminatorParams}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task CycleGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var generatorAtoB = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 32);

        var generatorBtoA = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 32);

        var discriminatorA = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 1);

        var discriminatorB = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 1);

        var cycleGan = new CycleGAN<float>(
            generatorAtoB,
            generatorBtoA,
            discriminatorA,
            discriminatorB,
            InputType.OneDimensional);

        // Act
        var genAtoBParams = cycleGan.GeneratorAtoB.GetParameterCount();
        var genBtoAParams = cycleGan.GeneratorBtoA.GetParameterCount();

        // Assert
        Assert.True(genAtoBParams > 0, $"CycleGAN GeneratorAtoB parameter count should be > 0, got {genAtoBParams}");
        Assert.True(genBtoAParams > 0, $"CycleGAN GeneratorBtoA parameter count should be > 0, got {genBtoAParams}");
    }

    #endregion

    #region Graph Neural Network Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var gnn = new GraphNeuralNetwork<float>(architecture, lossFunction: new CrossEntropyLoss<float>(),
            graphConvolutionalActivation: null, activationLayerActivation: null);
        var input = CreateRandomTensor([8, 16]); // 8 nodes, 16 features each

        // Act
        var output = gnn.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "GNN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var gnn = new GraphNeuralNetwork<float>(architecture, lossFunction: new CrossEntropyLoss<float>(),
            graphConvolutionalActivation: null, activationLayerActivation: null);

        // Act
        int parameterCount = (int)gnn.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"GNN parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphAttentionNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var gat = new GraphAttentionNetwork<float>(architecture, options: new GraphAttentionNetworkOptions { NumHeads = 2, NumLayers = 2 });
        var input = CreateRandomTensor([8, 16]); // 8 nodes, 16 features each

        // Act
        var output = gat.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "GAT output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphAttentionNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var gat = new GraphAttentionNetwork<float>(architecture, options: new GraphAttentionNetworkOptions { NumHeads = 2, NumLayers = 2 });

        // Act
        int parameterCount = (int)gat.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"GAT parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Vision Network Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ConvolutionalNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputDepth: 1,
            inputHeight: 8,
            inputWidth: 8,
            outputSize: 10);

        var cnn = new ConvolutionalNeuralNetwork<float>(architecture);
        var input = CreateRandomTensor([1, 8, 8]); // 1 channel, 8x8 image

        // Act
        var output = cnn.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "CNN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ConvolutionalNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputDepth: 1,
            inputHeight: 8,
            inputWidth: 8,
            outputSize: 10);

        var cnn = new ConvolutionalNeuralNetwork<float>(architecture);

        // Act
        var parameterCount = cnn.GetParameterCount();

        // Assert
        Assert.True(parameterCount > 0, $"CNN parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task FeedForwardNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 10,
            outputSize: 3);

        var ffnn = new FeedForwardNeuralNetwork<float>(architecture);
        var input = CreateRandomTensor([10]);

        // Act
        var output = ffnn.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "FFNN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task FeedForwardNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 10,
            outputSize: 3);

        var ffnn = new FeedForwardNeuralNetwork<float>(architecture);

        // Act
        int parameterCount = (int)ffnn.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"FFNN parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task RecurrentNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        // For RNN with 2D input [seqLen, features], set inputHeight (seqLen) and inputWidth (features)
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputHeight: 10,  // sequence length
            inputWidth: 16,   // features
            outputSize: 5);

        var rnn = new RecurrentNeuralNetwork<float>(architecture);
        var input = CreateSequenceInput(10, 16); // 10 timesteps, 16 features

        // Act
        var output = rnn.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "RNN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task RecurrentNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        // For RNN with 2D input [seqLen, features], set inputHeight (seqLen) and inputWidth (features)
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputHeight: 10,  // sequence length
            inputWidth: 16,   // features
            outputSize: 5);

        var rnn = new RecurrentNeuralNetwork<float>(architecture);

        // Act
        int parameterCount = (int)rnn.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"RNN parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Specialized Network Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task AttentionNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 10);

        var attentionNet = new AttentionNetwork<float>(architecture, sequenceLength: 16, embeddingSize: 32);
        var input = CreateSequenceInput(16, 32); // 16 timesteps, 32 features

        // Act
        var output = attentionNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "AttentionNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task AttentionNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 32,
            outputSize: 10);

        var attentionNet = new AttentionNetwork<float>(architecture, sequenceLength: 16, embeddingSize: 32);

        // Act
        int parameterCount = (int)attentionNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"AttentionNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task NeuralTuringMachine_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 8);

        var ntm = new NeuralTuringMachine<float>(
            architecture,
            memorySize: 32,
            memoryVectorSize: 16,
            controllerSize: 64,
            lossFunction: new CrossEntropyLoss<float>(),
            contentAddressingActivation: (IActivationFunction<float>?)null,
            gateActivation: null,
            outputActivation: null);

        var input = CreateSequenceInput(8, 16); // 8 timesteps, 16 features

        // Act
        var output = ntm.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "NTM output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task NeuralTuringMachine_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 8);

        var ntm = new NeuralTuringMachine<float>(
            architecture,
            memorySize: 32,
            memoryVectorSize: 16,
            controllerSize: 64,
            lossFunction: new CrossEntropyLoss<float>(),
            contentAddressingActivation: (IActivationFunction<float>?)null,
            gateActivation: null,
            outputActivation: null);

        // Act
        int parameterCount = (int)ntm.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"NTM parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Additional GAN Variant Tests

    [Fact(Timeout = 120000)]
    public async Task ACGAN_Predict_ProducesOutput()
    {
        // Arrange - GANs use ThreeDimensional input for image generation
        // For ThreeDimensional, inputSize must equal inputHeight * inputWidth * inputDepth
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,  // 8*8*1 = 64
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        // ACGAN discriminator output = 1 (real/fake) + numClasses (class labels) = 11
        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, // ACGAN discriminator outputs multiple values
            NetworkComplexity.Simple,
            inputSize: 64,  // 8*8*1 = 64
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 11);  // 1 + numClasses = 1 + 10 = 11

        var acgan = new ACGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            numClasses: 10,
            inputType: InputType.ThreeDimensional);

        var noiseInput = CreateRandomTensor([1, 8, 8]); // [channels, height, width]

        // Act
        var output = acgan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "ACGAN output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task ACGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange - GANs use ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,  // 8*8*1 = 64
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        // ACGAN discriminator output = 1 (real/fake) + numClasses (class labels) = 11
        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, // ACGAN discriminator outputs multiple values
            NetworkComplexity.Simple,
            inputSize: 64,  // 8*8*1 = 64
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 11);  // 1 + numClasses = 1 + 10 = 11

        var acgan = new ACGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            numClasses: 10,
            inputType: InputType.ThreeDimensional);

        // Act
        int parameterCount = (int)acgan.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"ACGAN parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task BigGAN_Predict_ProducesOutput()
    {
        // Arrange - BigGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var biggan = new BigGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            options: new BigGANOptions
            {
                LatentSize = 16,
                NumClasses = 10,
                ClassEmbeddingDim = 8,
                ImageChannels = 1,
                ImageHeight = 8,
                ImageWidth = 8,
                GeneratorChannels = 8,
                DiscriminatorChannels = 8,
            });

        // BigGAN expects 2D latent code [batch, latent_size]
        var noiseInput = CreateRandomTensor([1, 16]);

        // Act
        var output = biggan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "BigGAN output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task BigGAN_GetParameterCount_ReturnsPositiveValue()
    {
        await Task.Yield();

        // Arrange - BigGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var biggan = new BigGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            options: new BigGANOptions
            {
                LatentSize = 16,
                NumClasses = 10,
                ClassEmbeddingDim = 8,
                ImageChannels = 1,
                ImageHeight = 8,
                ImageWidth = 8,
            });

        // Act
        int parameterCount = (int)biggan.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"BigGAN parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task InfoGAN_Predict_ProducesOutput()
    {
        // Arrange - InfoGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var qNetworkArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 10);

        var infogan = new InfoGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            qNetworkArchitecture,
            latentCodeSize: 10,
            inputType: InputType.ThreeDimensional);

        var noiseInput = CreateRandomTensor([1, 8, 8]);

        // Act
        var output = infogan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "InfoGAN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task InfoGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange - InfoGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var qNetworkArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 10);

        var infogan = new InfoGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            qNetworkArchitecture,
            latentCodeSize: 10,
            inputType: InputType.ThreeDimensional);

        // Act
        int parameterCount = (int)infogan.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"InfoGAN parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task Pix2Pix_Predict_ProducesOutput()
    {
        // Arrange - Pix2Pix uses ThreeDimensional input for image-to-image translation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var pix2pix = new Pix2Pix<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            inputType: InputType.ThreeDimensional);

        var imageInput = CreateRandomTensor([1, 8, 8]); // [channels, height, width]

        // Act
        var output = pix2pix.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Pix2Pix output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task Pix2Pix_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange - Pix2Pix uses ThreeDimensional input for image-to-image translation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var pix2pix = new Pix2Pix<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            inputType: InputType.ThreeDimensional);

        // Act
        int parameterCount = (int)pix2pix.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Pix2Pix parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task ProgressiveGAN_Predict_ProducesOutput()
    {
        // Arrange - ProgressiveGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var progressiveGan = new ProgressiveGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            options: new ProgressiveGANOptions
            {
                LatentSize = 16,
                ImageChannels = 1,
                MaxResolutionLevel = 2, // 16x16 max
                GeneratorChannels = 8,
            });

        var noiseInput = CreateRandomTensor([16]);

        // Act
        var output = progressiveGan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "ProgressiveGAN output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task ProgressiveGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange - ProgressiveGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var progressiveGan = new ProgressiveGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            options: new ProgressiveGANOptions
            {
                LatentSize = 16,
                ImageChannels = 1,
                MaxResolutionLevel = 2,
                GeneratorChannels = 8,
            });

        // Act
        int parameterCount = (int)progressiveGan.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"ProgressiveGAN parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task SAGAN_Predict_ProducesOutput()
    {
        // Arrange - SAGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var sagan = new SAGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            options: new SAGANOptions
            {
                LatentSize = 16,
                ImageChannels = 1,
                ImageHeight = 8,
                ImageWidth = 8,
                GeneratorChannels = 8,
                DiscriminatorChannels = 8,
            });

        var noiseInput = CreateRandomTensor([16]);

        // Act
        var output = sagan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "SAGAN output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task SAGAN_GetParameterCount_ReturnsPositiveValue()
    {
        await Task.Yield();

        // Arrange - SAGAN uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var sagan = new SAGAN<float>(
            generatorArchitecture,
            discriminatorArchitecture,
            options: new SAGANOptions
            {
                LatentSize = 16,
                ImageChannels = 1,
                ImageHeight = 8,
                ImageWidth = 8,
            });

        // Act
        int parameterCount = (int)sagan.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"SAGAN parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task StyleGAN_Predict_ProducesOutput()
    {
        // Arrange - StyleGAN uses ThreeDimensional input for image generation
        var mappingNetworkArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 32);

        var synthesisNetworkArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var stylegan = new StyleGAN<float>(
            mappingNetworkArchitecture,
            synthesisNetworkArchitecture,
            discriminatorArchitecture,
            latentSize: 16,
            intermediateLatentSize: 32,
            inputType: InputType.ThreeDimensional);

        var noiseInput = CreateRandomTensor([16]);

        // Act
        var output = stylegan.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "StyleGAN output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task StyleGAN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange - StyleGAN uses ThreeDimensional input for image generation
        var mappingNetworkArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 32);

        var synthesisNetworkArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var discriminatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var stylegan = new StyleGAN<float>(
            mappingNetworkArchitecture,
            synthesisNetworkArchitecture,
            discriminatorArchitecture,
            latentSize: 16,
            intermediateLatentSize: 32,
            inputType: InputType.ThreeDimensional);

        // Act
        int parameterCount = (int)stylegan.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"StyleGAN parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task WGANGP_Predict_ProducesOutput()
    {
        // Arrange - WGANGP uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var criticArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var wgangp = new WGANGP<float>(
            generatorArchitecture,
            criticArchitecture,
            inputType: InputType.ThreeDimensional);

        var noiseInput = CreateRandomTensor([1, 8, 8]);

        // Act
        var output = wgangp.Predict(noiseInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "WGANGP output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task WGANGP_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange - WGANGP uses ThreeDimensional input for image generation
        var generatorArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 64);

        var criticArchitecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 64,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 1,
            outputSize: 1);

        var wgangp = new WGANGP<float>(
            generatorArchitecture,
            criticArchitecture,
            inputType: InputType.ThreeDimensional);

        // Act
        int parameterCount = (int)wgangp.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"WGANGP parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Additional Graph Neural Network Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphSAGENetwork_Predict_ProducesOutput()
    {
        // Arrange - GraphSAGENetwork uses OneDimensional input
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var graphSage = new GraphSAGENetwork<float>(
            architecture,
            options: new GraphSAGEOptions { AggregatorType = SAGEAggregatorType.Mean, NumLayers = 2 });

        // Create node features [numNodes, features]
        var nodeFeatures = CreateRandomTensor([8, 16]);

        // Create adjacency matrix [numNodes, numNodes] - required for graph networks
        var adjacencyMatrix = CreateRandomTensor([8, 8]);
        graphSage.SetAdjacencyMatrix(adjacencyMatrix);

        // Act
        var output = graphSage.Predict(nodeFeatures);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "GraphSAGENetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphSAGENetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var graphSage = new GraphSAGENetwork<float>(
            architecture,
            options: new GraphSAGEOptions { AggregatorType = SAGEAggregatorType.Mean, NumLayers = 2 });

        // Act
        int parameterCount = (int)graphSage.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"GraphSAGENetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphIsomorphismNetwork_Predict_ProducesOutput()
    {
        // Arrange - GraphIsomorphismNetwork uses OneDimensional input
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var gin = new GraphIsomorphismNetwork<float>(
            architecture,
            options: new GraphIsomorphismNetworkOptions { MlpHiddenDim = 32, NumLayers = 2 });

        // Create node features [numNodes, features]
        var nodeFeatures = CreateRandomTensor([8, 16]);

        // Create adjacency matrix [numNodes, numNodes] - required for graph networks
        var adjacencyMatrix = CreateRandomTensor([8, 8]);
        gin.SetAdjacencyMatrix(adjacencyMatrix);

        // Act
        var output = gin.Predict(nodeFeatures);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "GraphIsomorphismNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphIsomorphismNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var gin = new GraphIsomorphismNetwork<float>(
            architecture,
            options: new GraphIsomorphismNetworkOptions { MlpHiddenDim = 32, NumLayers = 2 });

        // Act
        int parameterCount = (int)gin.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"GraphIsomorphismNetwork parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Vision Architecture Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_Predict_ProducesOutput()
    {
        // Arrange - VGG requires ThreeDimensional input and VGGConfiguration
        var config = new VGGConfiguration(VGGVariant.VGG11, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var vgg = new VGGNetwork<float>(architecture, config, options: new AiDotNet.NeuralNetworks.Options.VGGOptions { ClassifierPoolSize = 1, ClassifierWidth = 64 });

        var imageInput = CreateRandomTensor([3, 32, 32]); // [channels, height, width]

        // Act
        var output = vgg.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "VGGNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VGGNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var config = new VGGConfiguration(VGGVariant.VGG11, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var vgg = new VGGNetwork<float>(architecture, config, options: new AiDotNet.NeuralNetworks.Options.VGGOptions { ClassifierPoolSize = 1, ClassifierWidth = 64 });

        // Act
        int parameterCount = (int)vgg.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"VGGNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ResNetNetwork_Predict_ProducesOutput()
    {
        // Arrange - ResNet requires ThreeDimensional input and ResNetConfiguration
        var config = new ResNetConfiguration(ResNetVariant.ResNet18, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var resnet = new ResNetNetwork<float>(architecture, config);

        var imageInput = CreateRandomTensor([3, 32, 32]);

        // Act
        var output = resnet.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "ResNetNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task ResNetNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var config = new ResNetConfiguration(ResNetVariant.ResNet18, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var resnet = new ResNetNetwork<float>(architecture, config);

        // Act
        int parameterCount = (int)resnet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"ResNetNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DenseNetNetwork_Predict_ProducesOutput()
    {
        // Arrange - DenseNet requires ThreeDimensional input and DenseNetConfiguration
        var config = new DenseNetConfiguration(DenseNetVariant.DenseNet121, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var densenet = new DenseNetNetwork<float>(architecture, config);

        var imageInput = CreateRandomTensor([3, 32, 32]);

        // Act
        var output = densenet.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "DenseNetNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DenseNetNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var config = new DenseNetConfiguration(DenseNetVariant.DenseNet121, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var densenet = new DenseNetNetwork<float>(architecture, config);

        // Act
        int parameterCount = (int)densenet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"DenseNetNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task EfficientNetNetwork_Predict_ProducesOutput()
    {
        // Arrange - EfficientNet requires ThreeDimensional input and EfficientNetConfiguration
        var config = new EfficientNetConfiguration(EfficientNetVariant.B0, numClasses: 10);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 224 * 224,
            inputHeight: 224,
            inputWidth: 224,
            inputDepth: 3,
            outputSize: 10);

        var efficientnet = new EfficientNetNetwork<float>(architecture, config);

        var imageInput = CreateRandomTensor([3, 224, 224]);

        // Act
        var output = efficientnet.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "EfficientNetNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task EfficientNetNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var config = new EfficientNetConfiguration(EfficientNetVariant.B0, numClasses: 10);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 224 * 224,
            inputHeight: 224,
            inputWidth: 224,
            inputDepth: 3,
            outputSize: 10);

        var efficientnet = new EfficientNetNetwork<float>(architecture, config);

        // Act
        int parameterCount = (int)efficientnet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"EfficientNetNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MobileNetV2Network_Predict_ProducesOutput()
    {
        // Arrange - MobileNetV2 requires ThreeDimensional input and MobileNetV2Configuration
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha100, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var mobilenet = new MobileNetV2Network<float>(architecture, config);

        var imageInput = CreateRandomTensor([3, 32, 32]);

        // Act
        var output = mobilenet.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "MobileNetV2Network output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MobileNetV2Network_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha100, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var mobilenet = new MobileNetV2Network<float>(architecture, config);

        // Act
        int parameterCount = (int)mobilenet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"MobileNetV2Network parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MobileNetV3Network_Predict_ProducesOutput()
    {
        // Arrange - MobileNetV3 requires ThreeDimensional input and MobileNetV3Configuration
        var config = new MobileNetV3Configuration(MobileNetV3Variant.Small, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var mobilenet = new MobileNetV3Network<float>(architecture, config);

        var imageInput = CreateRandomTensor([3, 32, 32]);

        // Act
        var output = mobilenet.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "MobileNetV3Network output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MobileNetV3Network_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var config = new MobileNetV3Configuration(MobileNetV3Variant.Small, numClasses: 10, inputHeight: 32, inputWidth: 32, inputChannels: 3);
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var mobilenet = new MobileNetV3Network<float>(architecture, config);

        // Act
        int parameterCount = (int)mobilenet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"MobileNetV3Network parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VisionTransformer_Predict_ProducesOutput()
    {
        // Arrange - VisionTransformer takes imageHeight, imageWidth, channels, patchSize, numClasses
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var vit = new VisionTransformer<float>(
            architecture,
            imageHeight: 32,
            imageWidth: 32,
            channels: 3,
            patchSize: 8,
            numClasses: 10,
            options: new VisionTransformerOptions
            {
                HiddenDim = 64,
                NumLayers = 2,
                NumHeads = 4,
                MlpDim = 128
            });

        var imageInput = CreateRandomTensor([3, 32, 32]);

        // Act
        var output = vit.Predict(imageInput);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "VisionTransformer output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VisionTransformer_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 3 * 32 * 32,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 10);

        var vit = new VisionTransformer<float>(
            architecture,
            imageHeight: 32,
            imageWidth: 32,
            channels: 3,
            patchSize: 8,
            numClasses: 10,
            options: new VisionTransformerOptions
            {
                HiddenDim = 64,
                NumLayers = 2,
                NumHeads = 4,
                MlpDim = 128
            });

        // Act
        int parameterCount = (int)vit.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"VisionTransformer parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Advanced Memory and Specialized Network Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DifferentiableNeuralComputer_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 8);

        var dnc = new DifferentiableNeuralComputer<float>(
            architecture,
            memorySize: 16,
            memoryWordSize: 8,
            controllerSize: 32,
            readHeads: 2,
            lossFunction: null,
            activationFunction: (IActivationFunction<float>?)null);

        var input = CreateRandomTensor([16]);

        // Act
        var output = dnc.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "DifferentiableNeuralComputer output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DifferentiableNeuralComputer_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 8);

        var dnc = new DifferentiableNeuralComputer<float>(
            architecture,
            memorySize: 16,
            memoryWordSize: 8,
            controllerSize: 32,
            readHeads: 2,
            lossFunction: null,
            activationFunction: (IActivationFunction<float>?)null);

        // Act
        int parameterCount = (int)dnc.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"DifferentiableNeuralComputer parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DeepBoltzmannMachine_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 16);

        var dbm = new DeepBoltzmannMachine<float>(
            architecture,
            lossFunction: null,
            activationFunction: (IActivationFunction<float>?)null,
            options: new DeepBoltzmannMachineOptions { Epochs = 10 });

        var input = CreateRandomTensor([16]);

        // Act
        var output = dbm.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "DeepBoltzmannMachine output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task DeepBoltzmannMachine_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 16);

        var dbm = new DeepBoltzmannMachine<float>(
            architecture,
            lossFunction: null,
            activationFunction: (IActivationFunction<float>?)null,
            options: new DeepBoltzmannMachineOptions { Epochs = 10 });

        // Act
        int parameterCount = (int)dbm.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"DeepBoltzmannMachine parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HyperbolicNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 8);

        var hyperbolicNet = new HyperbolicNeuralNetwork<float>(
            architecture,
            options: new HyperbolicNeuralNetworkOptions { Curvature = -1.0 });

        var input = CreateRandomTensor([16]);

        // Act
        var output = hyperbolicNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "HyperbolicNeuralNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HyperbolicNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 8);

        var hyperbolicNet = new HyperbolicNeuralNetwork<float>(
            architecture,
            options: new HyperbolicNeuralNetworkOptions { Curvature = -1.0 });

        // Act
        int parameterCount = (int)hyperbolicNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"HyperbolicNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task OctonionNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 16, // Must be divisible by 8 for octonions
            outputSize: 8);

        var octonionNet = new OctonionNeuralNetwork<float>(
            architecture);

        var input = CreateRandomTensor([16]);

        // Act
        var output = octonionNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "OctonionNeuralNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task OctonionNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 8);

        var octonionNet = new OctonionNeuralNetwork<float>(
            architecture);

        // Act
        int parameterCount = (int)octonionNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"OctonionNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task QuantumNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 4, // Small for quantum simulation
            outputSize: 2);

        var quantumNet = new QuantumNeuralNetwork<float>(
            architecture,
            numQubits: 4);

        var input = CreateRandomTensor([4]);

        // Act
        var output = quantumNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "QuantumNeuralNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task QuantumNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 4,
            outputSize: 2);

        var quantumNet = new QuantumNeuralNetwork<float>(
            architecture,
            numQubits: 4);

        // Act
        int parameterCount = (int)quantumNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"QuantumNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region HTMNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HTMNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var htmNet = new HTMNetwork<float>(
            architecture,
            // Small for testing
            options: new HTMNetworkOptions { ColumnCount = 128, CellsPerColumn = 8 });

        var input = CreateRandomTensor([16]);

        // Act
        var output = htmNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "HTMNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HTMNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

        var htmNet = new HTMNetwork<float>(
            architecture,
            options: new HTMNetworkOptions { ColumnCount = 128, CellsPerColumn = 8 });

        // Act
        int parameterCount = (int)htmNet.ParameterCount;

        // Assert
        Assert.True(parameterCount >= 0, $"HTMNetwork parameter count should be >= 0, got {parameterCount}");
    }

    #endregion

    #region HopeNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HopeNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 32);

        var hopeNet = new HopeNetwork<float>(
            architecture,
            options: new HopeNetworkOptions { HiddenDim = 64, NumCMSLevels = 2, NumRecurrentLayers = 2, InContextLearningLevels = 2 });

        var input = CreateRandomTensor([64]);

        // Act
        var output = hopeNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "HopeNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task HopeNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple,
            inputSize: 64,
            outputSize: 32);

        var hopeNet = new HopeNetwork<float>(
            architecture,
            options: new HopeNetworkOptions { HiddenDim = 64, NumCMSLevels = 2 });

        // Act
        int parameterCount = (int)hopeNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"HopeNetwork parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region NEAT Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task NEAT_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 4,
            outputSize: 2);

        var neat = new NEAT<float>(
            architecture,
            populationSize: 10,
            options: new NEATOptions { WeightMutationRate = 0.8, CrossoverRate = 0.75 });

        var input = CreateRandomTensor([4]);

        // Act
        var output = neat.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "NEAT output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task NEAT_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 4,
            outputSize: 2);

        var neat = new NEAT<float>(architecture, populationSize: 10);

        // Act
        int parameterCount = (int)neat.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"NEAT parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region SuperNet Tests

    [Fact(Timeout = 120000)]
    public async Task SuperNet_Predict_ProducesOutput()
    {
        // Arrange
        var searchSpace = new MobileNetSearchSpace<float>();
        var superNet = new SuperNet<float>(searchSpace, numNodes: 3);

        var input = CreateRandomTensor([16]);

        // Act
        var output = superNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "SuperNet output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task SuperNet_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var searchSpace = new MobileNetSearchSpace<float>();
        var superNet = new SuperNet<float>(searchSpace, numNodes: 3);

        // Act
        int parameterCount = (int)superNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"SuperNet parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region OccupancyNeuralNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task OccupancyNeuralNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 8,  // Sensor features (temp, humidity, CO2, etc.)
            outputSize: 1); // Occupancy binary output

        var occNet = new OccupancyNeuralNetwork<float>(
            architecture,
            options: new OccupancyNeuralNetworkOptions { IncludeTemporalData = false });

        var input = CreateRandomTensor([8]);

        // Act
        var output = occNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "OccupancyNeuralNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task OccupancyNeuralNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 8,
            outputSize: 1);

        var occNet = new OccupancyNeuralNetwork<float>(
            architecture,
            options: new OccupancyNeuralNetworkOptions { IncludeTemporalData = false });

        // Act
        int parameterCount = (int)occNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"OccupancyNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region GraphGenerationModel Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphGenerationModel_Predict_ProducesOutput()
    {
        // Arrange
        var graphGen = new GraphGenerationModel<float>(
            options: new GraphGenerationModelOptions
            {
                InputFeatures = 8, HiddenDim = 16, LatentDim = 8,
                NumEncoderLayers = 2, MaxNodes = 20,
            });

        // Input: node features [numNodes, features]
        var input = CreateRandomTensor([10, 8]);

        // Act
        var output = graphGen.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "GraphGenerationModel output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task GraphGenerationModel_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var graphGen = new GraphGenerationModel<float>(
            options: new GraphGenerationModelOptions
            { InputFeatures = 8, HiddenDim = 16, LatentDim = 8 });

        // Act
        int parameterCount = (int)graphGen.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"GraphGenerationModel parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region UNet3D Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task UNet3D_Predict_ProducesOutput()
    {
        // Arrange - 3D networks need inputHeight, inputWidth, inputDepth
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 8,  // 8x8x8 voxel grid
            outputSize: 4);

        var unet3d = new UNet3D<float>(
            architecture,
            options: new UNet3DOptions { VoxelResolution = 8, NumEncoderBlocks = 2, BaseFilters = 8 });

        // Input: 3D voxel grid [C, D, H, W]
        var input = CreateRandomTensor([1, 8, 8, 8]);

        // Act
        var output = unet3d.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "UNet3D output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task UNet3D_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 8,
            outputSize: 4);

        var unet3d = new UNet3D<float>(architecture, options: new UNet3DOptions { VoxelResolution = 8, NumEncoderBlocks = 2, BaseFilters = 8 });

        // Act
        int parameterCount = (int)unet3d.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"UNet3D parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region VoxelCNN Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VoxelCNN_Predict_ProducesOutput()
    {
        // Arrange - 3D networks need inputHeight, inputWidth, inputDepth
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 8,
            outputSize: 4);

        var voxelCnn = new VoxelCNN<float>(
            architecture,
            options: new VoxelCNNOptions { VoxelResolution = 8, NumConvBlocks = 2, BaseFilters = 8 });

        var input = CreateRandomTensor([1, 8, 8, 8]);

        // Act
        var output = voxelCnn.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "VoxelCNN output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VoxelCNN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 8,
            outputSize: 4);

        var voxelCnn = new VoxelCNN<float>(architecture, options: new VoxelCNNOptions { VoxelResolution = 8, NumConvBlocks = 2, BaseFilters = 8 });

        // Act
        int parameterCount = (int)voxelCnn.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"VoxelCNN parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region MeshCNN Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MeshCNN_Predict_ProducesOutput()
    {
        // Arrange - Use simplified constructor
        int numEdges = 100;
        int maxAdjacent = 4;
        var meshCnn = new MeshCNN<float>(new MeshCNNOptions { NumClasses = 4, InputFeatures = 5 });

        // Create edge adjacency: each edge has up to maxAdjacent neighboring edges
        var edgeAdjacency = new int[numEdges, maxAdjacent];
        for (int i = 0; i < numEdges; i++)
        {
            for (int j = 0; j < maxAdjacent; j++)
            {
                // Simple adjacency: circular neighbors
                edgeAdjacency[i, j] = (i + j - 1 + numEdges) % numEdges;
            }
        }
        meshCnn.SetEdgeAdjacency(edgeAdjacency);

        // Input: edge features [numEdges, features]
        var input = CreateRandomTensor([numEdges, 5]);

        // Act
        var output = meshCnn.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "MeshCNN output should have elements");
    }

    [Fact]
    public async Task MeshCNN_Predict_EmptyEdges_ThrowsClearError()
    {
        await Task.Yield();
        // Arrange - valid adjacency, but an empty-mesh (0-edge) input. Without the
        // guard the [0, features] input reshapes to a degenerate [1, 0, channels]
        // tensor that fails downstream in pooling with an opaque error.
        int maxAdjacent = 4;
        var meshCnn = new MeshCNN<float>(new MeshCNNOptions { NumClasses = 4, InputFeatures = 5 });
        var edgeAdjacency = new int[4, maxAdjacent];
        meshCnn.SetEdgeAdjacency(edgeAdjacency);

        var emptyInput = CreateRandomTensor([0, 5]);

        // Act + Assert - fails fast with a clear, actionable message.
        var ex = Assert.ThrowsAny<ArgumentException>(() => meshCnn.Predict(emptyInput));
        Assert.Contains("0", ex.Message);
        Assert.Contains("axis", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task MeshCNN_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var meshCnn = new MeshCNN<float>(new MeshCNNOptions { NumClasses = 4, InputFeatures = 5 });

        // Act
        int parameterCount = (int)meshCnn.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"MeshCNN parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region SpiralNet Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SpiralNet_Predict_ProducesOutput()
    {
        // Arrange - Use default constructor
        int numVertices = 100;
        int spiralLength = 9; // Typical spiral length (center + 8 neighbors)
        var spiralNet = new SpiralNet<float>();

        // Create spiral indices: for each vertex, indices of its spiral neighborhood
        var spiralIndices = new int[numVertices, spiralLength];
        for (int i = 0; i < numVertices; i++)
        {
            for (int j = 0; j < spiralLength; j++)
            {
                // Simple spiral: circular neighbors around each vertex
                spiralIndices[i, j] = (i + j) % numVertices;
            }
        }
        spiralNet.SetSpiralIndices(spiralIndices);

        // Input: vertex features [numVertices, features]
        var input = CreateRandomTensor([numVertices, 3]);

        // Act
        var output = spiralNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "SpiralNet output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task SpiralNet_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange. SpiralNet's layers are lazy by design: SpiralConv / BatchNorm /
        // GlobalPooling bind their shapes to the rank of the first real input
        // (rank-2 [V, C] or rank-3 [B, V, C]), so ParameterCount reads 0 until a
        // warm-up Predict materializes the weights — the documented pattern in
        // SpiralNetTests.Parameters_ShouldBeNonEmpty. Ctor-time materialization
        // was tried and reverted: it must guess an input rank, and a wrong guess
        // mis-sizes BatchNorm so real Predicts collapse to constant output.
        var spiralNet = new SpiralNet<float>();
        var warmupInput = CreateRandomTensor([64, 3]);

        // Act
        spiralNet.Predict(warmupInput);
        long parameterCount = spiralNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"SpiralNet parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region AudioVisualCorrespondenceNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task AudioVisualCorrespondenceNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 128);

        var avNet = new AudioVisualCorrespondenceNetwork<float>(architecture, options: new AudioVisualCorrespondenceOptions { EmbeddingDimension = 64, NumEncoderLayers = 2 });

        // Combined audio-visual input
        var input = CreateRandomTensor([1, 256]);

        // Act
        var output = avNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "AudioVisualCorrespondenceNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task AudioVisualCorrespondenceNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 128);

        var avNet = new AudioVisualCorrespondenceNetwork<float>(architecture, options: new AudioVisualCorrespondenceOptions { EmbeddingDimension = 64, NumEncoderLayers = 2 });

        // Act
        int parameterCount = (int)avNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"AudioVisualCorrespondenceNetwork parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region AudioVisualEventLocalizationNetwork Tests

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task AudioVisualEventLocalizationNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);  // 10 event classes

        var avelNet = new AudioVisualEventLocalizationNetwork<float>(architecture, eventCategories: new[] { "speech", "music", "noise", "silence", "ambient" }, options: new AudioVisualEventLocalizationOptions { EmbeddingDimension = 64, NumEncoderLayers = 2 });

        var input = CreateRandomTensor([1, 256]);

        // Act
        var output = avelNet.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "AudioVisualEventLocalizationNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task AudioVisualEventLocalizationNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var avelNet = new AudioVisualEventLocalizationNetwork<float>(architecture, options: new AudioVisualEventLocalizationOptions { EmbeddingDimension = 64, NumEncoderLayers = 2 });

        // Act
        int parameterCount = (int)avelNet.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"AudioVisualEventLocalizationNetwork parameter count should be > 0, got {parameterCount}");
    }

    #endregion

    #region Multimodal Vision-Language Model Tests

    [Fact(Timeout = 120000)]
    public async Task BlipNeuralNetwork_NativeMode_Predict_ProducesOutput()
    {
        // Arrange - using native mode constructor (no ONNX files required)
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var blip = new BlipNeuralNetwork<float>(architecture, options: new BlipOptions { ImageSize = 64, Channels = 3, PatchSize = 8, VocabSize = 1000, MaxSequenceLength = 16, EmbeddingDimension = 64, HiddenDim = 128, NumEncoderLayers = 2, NumDecoderLayers = 2, NumHeads = 4, MlpDim = 256 });

        // Use image-like input: [channels, height, width] = [3, 64, 64]
        var input = CreateRandomTensor([3, 64, 64]);

        // Act
        var output = blip.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "BlipNeuralNetwork output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task BlipNeuralNetwork_NativeMode_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var blip = new BlipNeuralNetwork<float>(architecture, options: new BlipOptions { ImageSize = 64, PatchSize = 8, EmbeddingDimension = 64, HiddenDim = 128, NumEncoderLayers = 2, NumDecoderLayers = 2, NumHeads = 4 });

        // Act
        int parameterCount = (int)blip.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"BlipNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task Blip2NeuralNetwork_NativeMode_Predict_ProducesOutput()
    {
        // Arrange - using native mode constructor (no ONNX files required)
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var blip2 = new Blip2NeuralNetwork<float>(architecture, options: new Blip2Options { ImageSize = 56, Channels = 3, PatchSize = 14, VocabSize = 1000, MaxSequenceLength = 16, EmbeddingDimension = 64, QformerHiddenDim = 128, VisionDim = 128, LmHiddenDim = 128, NumQformerLayers = 2, NumQueryTokens = 8, NumHeads = 4, NumLmDecoderLayers = 2 });

        // Use image-like input: [channels, height, width]
        var input = CreateRandomTensor([3, 56, 56]);

        // Act
        var output = blip2.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Blip2NeuralNetwork output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task Blip2NeuralNetwork_NativeMode_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var blip2 = new Blip2NeuralNetwork<float>(architecture, options: new Blip2Options { ImageSize = 56, PatchSize = 14, EmbeddingDimension = 64, QformerHiddenDim = 128, NumQformerLayers = 2, NumQueryTokens = 8, NumHeads = 4 });

        // Act
        int parameterCount = (int)blip2.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Blip2NeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task FlamingoNeuralNetwork_NativeMode_Predict_ProducesOutput()
    {
        // Arrange - using native mode constructor
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var flamingo = new FlamingoNeuralNetwork<float>(architecture, options: new FlamingoOptions { EmbeddingDimension = 64, MaxSequenceLength = 32, ImageSize = 56, Channels = 3, NumPerceiverTokens = 8, MaxImagesInContext = 2, VisionDim = 64, LmHiddenDim = 128, VisionLayers = 2, NumLmLayers = 4, NumHeads = 4, VocabSize = 1000, NumPerceiverLayers = 2 });

        // Use image-like input
        var input = CreateRandomTensor([3, 56, 56]);

        // Act
        var output = flamingo.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "FlamingoNeuralNetwork output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task FlamingoNeuralNetwork_NativeMode_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var flamingo = new FlamingoNeuralNetwork<float>(architecture, options: new FlamingoOptions { EmbeddingDimension = 64, ImageSize = 56, VisionDim = 64, LmHiddenDim = 128, VisionLayers = 2, NumLmLayers = 4, NumHeads = 4 });

        // Act
        int parameterCount = (int)flamingo.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"FlamingoNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task LLaVANeuralNetwork_NativeMode_Predict_ProducesOutput()
    {
        // Arrange - using native mode constructor
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var llava = new LLaVANeuralNetwork<float>(architecture, options: new LLaVAOptions { ImageSize = 56, Channels = 3, PatchSize = 14, VocabSize = 1000, MaxSequenceLength = 32, EmbeddingDimension = 128, VisionDim = 64, VisionLayers = 2, NumLmLayers = 2, NumHeads = 4 });

        // Use image-like input
        var input = CreateRandomTensor([3, 56, 56]);

        // Act
        var output = llava.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "LLaVANeuralNetwork output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task LLaVANeuralNetwork_NativeMode_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var llava = new LLaVANeuralNetwork<float>(architecture, options: new LLaVAOptions { ImageSize = 56, PatchSize = 14, EmbeddingDimension = 128, VisionDim = 64, VisionLayers = 2, NumLmLayers = 2, NumHeads = 4 });

        // Act
        int parameterCount = (int)llava.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"LLaVANeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task ImageBindNeuralNetwork_NativeMode_Predict_ProducesOutput()
    {
        // Arrange - using native mode constructor
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var imageBind = new ImageBindNeuralNetwork<float>(architecture, options: new ImageBindOptions { ImageSize = 56, Channels = 3, PatchSize = 14, VocabSize = 1000, MaxSequenceLength = 16, EmbeddingDimension = 64, HiddenDim = 128, NumEncoderLayers = 2, NumHeads = 4, AudioSampleRate = 16000, AudioMaxDuration = 2, ImuTimesteps = 100, NumVideoFrames = 2 });

        // Use image-like input
        var input = CreateRandomTensor([3, 56, 56]);

        // Act
        var output = imageBind.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "ImageBindNeuralNetwork output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task ImageBindNeuralNetwork_NativeMode_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var imageBind = new ImageBindNeuralNetwork<float>(architecture, options: new ImageBindOptions { ImageSize = 56, PatchSize = 14, EmbeddingDimension = 64, HiddenDim = 128, NumEncoderLayers = 2, NumHeads = 4 });

        // Act
        int parameterCount = (int)imageBind.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"ImageBindNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VideoCLIPNeuralNetwork_NativeMode_Predict_ProducesOutput()
    {
        // Arrange - using native mode constructor
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var videoCLIP = new VideoCLIPNeuralNetwork<float>(architecture, options: new VideoCLIPOptions { ImageSize = 56, Channels = 3, PatchSize = 14, VocabSize = 1000, MaxSequenceLength = 16, EmbeddingDimension = 64, VisionDim = 128, TextHiddenDim = 64, NumFrameEncoderLayers = 2, NumTemporalLayers = 2, NumTextLayers = 2, NumHeads = 4, NumFrames = 4, FrameRate = 1.0 });

        // Use video-like input: [frames, channels, height, width]
        var input = CreateRandomTensor([4, 3, 56, 56]);

        // Act
        var output = videoCLIP.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "VideoCLIPNeuralNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task VideoCLIPNeuralNetwork_NativeMode_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var videoCLIP = new VideoCLIPNeuralNetwork<float>(architecture, options: new VideoCLIPOptions { ImageSize = 56, PatchSize = 14, EmbeddingDimension = 64, VisionDim = 128, TextHiddenDim = 64, NumFrameEncoderLayers = 2, NumTemporalLayers = 2, NumTextLayers = 2, NumHeads = 4, NumFrames = 4 });

        // Act
        int parameterCount = (int)videoCLIP.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"VideoCLIPNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task UnifiedMultimodalNetwork_Predict_ProducesOutput()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var unified = new UnifiedMultimodalNetwork<float>(architecture, seed: 42, options: new UnifiedMultimodalNetworkOptions { EmbeddingDimension = 64, MaxSequenceLength = 32, NumTransformerLayers = 2 });

        // Use simple 2D input
        var input = CreateRandomTensor([1, 64]);

        // Act
        var output = unified.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "UnifiedMultimodalNetwork output should have elements");
    }

    [Trait("Category", "ModelFamilyDuplicate")]
    [Fact(Timeout = 120000)]
    public async Task UnifiedMultimodalNetwork_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var unified = new UnifiedMultimodalNetwork<float>(architecture, options: new UnifiedMultimodalNetworkOptions { EmbeddingDimension = 64, MaxSequenceLength = 32, NumTransformerLayers = 2 });

        // Act
        int parameterCount = (int)unified.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"UnifiedMultimodalNetwork parameter count should be > 0, got {parameterCount}");
    }

    [Fact(Timeout = 120000)]
    public async Task Gpt4VisionNeuralNetwork_NativeMode_Predict_ProducesOutput()
    {
        // Arrange - using native mode constructor with mock tokenizer
        // The architecture declares the image the test feeds, [3, 56, 56]. It used to declare a 256-wide
        // TwoDimensional input, so Predict coerced the image to that shape and the vision tower saw a single
        // patch; the old encoder silently embedded it against a 17-row positional table.
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputDepth: 3, inputHeight: 56, inputWidth: 56,
            outputSize: 10);

        // Create a simple tokenizer for testing
        var tokenizer = AiDotNet.Tokenization.ClipTokenizerFactory.CreateSimple();

        var gpt4v = new Gpt4VisionNeuralNetwork<float>(architecture, tokenizer, options: new Gpt4VisionOptions { EmbeddingDimension = 128, VisionDim = 64, MaxSequenceLength = 32, ContextWindowSize = 256, ImageSize = 56, HiddenDim = 128, VisionLayers = 2, NumLmLayers = 2, NumHeads = 4, PatchSize = 14, VocabSize = 1000, MaxImagesPerRequest = 2 });

        // Use image-like input
        var input = CreateRandomTensor([3, 56, 56]);

        // Act
        var output = gpt4v.Predict(input);

        // Assert
        Assert.NotNull(output);
        Assert.True(output.Length > 0, "Gpt4VisionNeuralNetwork output should have elements");
    }

    [Fact(Timeout = 120000)]
    public async Task Gpt4VisionNeuralNetwork_NativeMode_GetParameterCount_ReturnsPositiveValue()
    {
        // Arrange
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Simple,
            inputSize: 256,
            outputSize: 10);

        var tokenizer = AiDotNet.Tokenization.ClipTokenizerFactory.CreateSimple();

        var gpt4v = new Gpt4VisionNeuralNetwork<float>(architecture, tokenizer, options: new Gpt4VisionOptions { EmbeddingDimension = 128, VisionDim = 64, ImageSize = 56, HiddenDim = 128, VisionLayers = 2, NumLmLayers = 2, NumHeads = 4, PatchSize = 14 });

        // Act
        int parameterCount = (int)gpt4v.ParameterCount;

        // Assert
        Assert.True(parameterCount > 0, $"Gpt4VisionNeuralNetwork parameter count should be > 0, got {parameterCount}");
    }

    #endregion
}
