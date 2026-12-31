using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

public class ColdReloadAndLatentParityTests
{
    [Fact]
    public void MCDropoutNeuralNetwork_ColdSerializeDeserialize_AndSingleRowVsBatch_MatchExactly()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 4,
            outputSize: 2);
        var model = new MCDropoutNeuralNetwork<float>(arch, new MCDropoutNeuralNetworkOptions
        {
            NumSamples = 4,
            DropoutRate = 0.2,
            Seed = 42
        });

        var trainX = new Tensor<float>(new[] { 4, 4 });
        var trainY = new Tensor<float>(new[] { 4, 2 });
        for (int i = 0; i < trainX.Length; i++) trainX[i] = 0.1f * (i + 1);
        for (int i = 0; i < trainY.Length; i++) trainY[i] = 0.2f * (i + 1);
        model.Train(trainX, trainY);

        var singleRow = new Tensor<float>(new[] { 1, 4 });
        for (int j = 0; j < 4; j++) singleRow[j] = trainX[0, j];

        var batchPred = model.Predict(trainX);
        var singlePred = model.Predict(singleRow);
        for (int j = 0; j < 2; j++)
        {
            Assert.Equal(singlePred[0, j], batchPred[0, j], precision: 5);
        }

        byte[] payload = model.Serialize();
        var reloaded = new MCDropoutNeuralNetwork<float>(arch, new MCDropoutNeuralNetworkOptions
        {
            NumSamples = 4,
            DropoutRate = 0.2
        });
        reloaded.Deserialize(payload);

        var afterPred = reloaded.Predict(singleRow);
        for (int j = 0; j < 2; j++)
        {
            Assert.Equal(singlePred[0, j], afterPred[0, j]);
        }
    }

    [Fact]
    public void AutoDiffTabGenerator_ColdSerializeDeserialize_MatchesExactly()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 4,
            outputSize: 4);
        var options = new AutoDiffTabOptions<float>
        {
            MLPDimensions = new[] { 16 },
            TimestepEmbeddingDimension = 8,
            MaxTimesteps = 10,
            Epochs = 1,
            BatchSize = 4,
            DropoutRate = 0.0,
            Seed = 123
        };
        var model = new AutoDiffTabGenerator<float>(arch, options);

        // Train with 6 columns (wider than Architecture.OutputSize=4) to exercise EnsureSizedForInput + reload.
        var input = new Tensor<float>(new[] { 4, 6 });
        var target = new Tensor<float>(new[] { 4, 6 });
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = 0.05f * ((i % 7) - 3);
            target[i] = 0.03f * ((i % 5) - 2);
        }
        model.Train(input, target);

        var before = model.Predict(input);
        byte[] payload = model.Serialize();

        var reloaded = new AutoDiffTabGenerator<float>(arch, options);
        reloaded.Deserialize(payload);
        var after = reloaded.Predict(input);

        Assert.Equal(before._shape, after._shape);
        for (int i = 0; i < before.Length; i++)
        {
            Assert.Equal(before[i], after[i]);
        }
    }

    [Fact]
    public void PointEModel_TrainImage_ThenPredict_Succeeds()
    {
        var model = new PointEModel<float>(seed: 42);
        var image = new Tensor<float>(new[] { 1, 3, 8, 8 });
        for (int i = 0; i < image.Length; i++) image[i] = 0.01f * (i % 13);

        model.Train(image, image);
        var output = model.Predict(image);

        Assert.True(output.Length > 0);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.True(float.IsFinite(output[i]));
        }
    }

    [Fact]
    public void ShapEModel_TrainImage_ThenPredict_Succeeds()
    {
        var model = new ShapEModel<float>(seed: 42);
        var image = new Tensor<float>(new[] { 1, 3, 8, 8 });
        for (int i = 0; i < image.Length; i++) image[i] = 0.01f * (i % 11);

        model.Train(image, image);
        var output = model.Predict(image);

        Assert.True(output.Length > 0);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.True(float.IsFinite(output[i]));
        }
    }

    [Fact]
    public void StableCascadeModel_TrainImage_ThenPredict_Succeeds()
    {
        var model = new StableCascadeModel<float>(seed: 42);
        var image = new Tensor<float>(new[] { 1, 3, 8, 8 });
        for (int i = 0; i < image.Length; i++) image[i] = 0.01f * (i % 17);

        model.Train(image, image);
        var output = model.Predict(image);

        Assert.True(output.Length > 0);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.True(float.IsFinite(output[i]));
        }
    }
}
