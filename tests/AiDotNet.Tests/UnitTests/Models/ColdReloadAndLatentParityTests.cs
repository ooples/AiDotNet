using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;
using AiDotNet.VisionLanguage.Generative;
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

        Assert.Equal(new[] { 4, 6 }, before._shape);
        Assert.Equal(new[] { 4, 6 }, after._shape);
        for (int i = 0; i < before.Length; i++)
        {
            Assert.Equal(before[i], after[i]);
        }
    }

    [Fact]
    public void PointEModel_RejectsImageSpaceTraining_AndTrainsOnNativeLatents()
    {
        var model = new PointEModel<float>(seed: 42);
        var image = new Tensor<float>(new[] { 1, 3, 8, 8 });
        for (int i = 0; i < image.Length; i++) image[i] = 0.01f * (i % 13);

        Assert.Throws<ArgumentException>(() => model.Train(image, image));

        model.TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent;
        var nativeLatent = new Tensor<float>(new[] { 1, 6, 4, 4 });
        for (int i = 0; i < nativeLatent.Length; i++) nativeLatent[i] = 0.01f * (i % 13);
        model.Train(nativeLatent, nativeLatent);
        var output = model.Predict(nativeLatent);

        Assert.True(output.Length > 0);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(float.IsNaN(output[i]) || float.IsInfinity(output[i]));
        }
    }

    [Fact]
    public void ShapEModel_RejectsImageSpaceTraining_AndTrainsOnNativeLatents()
    {
        var model = new ShapEModel<float>(seed: 42);
        var image = new Tensor<float>(new[] { 1, 3, 8, 8 });
        for (int i = 0; i < image.Length; i++) image[i] = 0.01f * (i % 11);

        Assert.Throws<ArgumentException>(() => model.Train(image, image));

        model.TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent;
        var nativeLatent = new Tensor<float>(new[] { 1, 1024, 1, 1 });
        for (int i = 0; i < nativeLatent.Length; i++) nativeLatent[i] = 0.01f * (i % 11);
        model.Train(nativeLatent, nativeLatent);
        var output = model.Predict(nativeLatent);

        Assert.True(output.Length > 0);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(float.IsNaN(output[i]) || float.IsInfinity(output[i]));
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
            Assert.False(float.IsNaN(output[i]) || float.IsInfinity(output[i]));
        }
    }

    [Fact]
    public void CoCa_GIT_PaLI_Accept4DImageBatches()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 4,
            inputWidth: 4,
            inputDepth: 3,
            outputSize: 16);
        var images = new Tensor<float>(new[] { 2, 3, 4, 4 });
        for (int i = 0; i < images.Length; i++) images[i] = 0.02f * (i % 13);

        var coca = new CoCa<float>(arch, new CoCaOptions { ImageSize = 4, VisionDim = 16, DecoderDim = 16, NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        var git = new GIT<float>(arch, new GITOptions { ImageSize = 4, VisionDim = 16, DecoderDim = 16, NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        var pali = new PaLI<float>(arch, new PaLIOptions { ImageSize = 4, VisionDim = 16, DecoderDim = 16, NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 2, DropoutRate = 0.0 });

        var outCoca = coca.Predict(images);
        var outGit = git.Predict(images);
        var outPali = pali.Predict(images);

        Assert.Equal(2, outCoca._shape[0]);
        Assert.Equal(2, outGit._shape[0]);
        Assert.Equal(2, outPali._shape[0]);
    }

    [Fact]
    public void KOSMOS1_And_KOSMOS2_ReturnBatchedLogitsForImageBatches()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: 8,
            inputWidth: 8,
            inputDepth: 3,
            outputSize: 16);
        var images = new Tensor<float>(new[] { 2, 3, 8, 8 });
        for (int i = 0; i < images.Length; i++) images[i] = 0.03f * (i % 11);

        var k1 = new KOSMOS1<float>(arch, new KOSMOS1Options { ImageSize = 8, PatchSize = 4, VisionDim = 16, DecoderDim = 16, NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 2, NumImageTokens = 2, VocabSize = 32, MaxSequenceLength = 16 });
        var k2 = new KOSMOS2<float>(arch, new KOSMOS2Options { ImageSize = 8, PatchSize = 4, VisionDim = 16, DecoderDim = 16, NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 2, NumImageTokens = 2, VocabSize = 32, MaxSequenceLength = 16 });

        var out1 = k1.Predict(images);
        var out2 = k2.Predict(images);

        Assert.Equal(3, out1.Rank);
        Assert.Equal(2, out1._shape[0]);
        Assert.Equal(3, out2.Rank);
        Assert.Equal(2, out2._shape[0]);

        var caption = new Tensor<float>(new[] { 2, 3 });
        for (int i = 0; i < caption.Length; i++) caption[i] = (i % 5) + 1;
        k1.Train(images, caption);
        k2.Train(images, caption);
    }

    [Fact]
    public void Pix2Pix_AcceptsRank2FlattenedImages()
    {
        var pix2pix = new Pix2Pix<float>(new AiDotNet.NeuralNetworks.Options.Pix2PixOptions
        {
            ImageHeight = 32,
            ImageWidth = 32,
            InputChannels = 3,
            OutputChannels = 3,
            GeneratorChannels = 8,
            DiscriminatorChannels = 8,
            UNetDepth = 5,
            DiscriminatorLayers = 1,
            DropoutRate = 0.0
        });
        var flat = new Tensor<float>(new[] { 2, 3 * 32 * 32 });
        for (int i = 0; i < flat.Length; i++) flat[i] = 0.01f * (i % 7);

        var output = pix2pix.Predict(flat);
        Assert.Equal(2, output._shape[0]);
    }
}
