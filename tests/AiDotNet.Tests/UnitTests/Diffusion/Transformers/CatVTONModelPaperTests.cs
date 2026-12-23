using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.VirtualTryOn;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>
/// CatVTON against its paper (arXiv:2407.15886): the sizes it states, the joined picture of Eq. 1 to 5, the trained layers and
/// DREAM. The checks are derived from the paper; no output of another implementation is compared.
/// </summary>
public class CatVTONModelPaperTests
{
    private const int Side = 16;

    private static float[] Numbers(int count, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        return Enumerable.Range(0, count).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
    }

    private static Tensor<float> Picture(int seed, int batch = 1, int side = Side, int channels = 3) =>
        new(Numbers(batch * channels * side * side, seed), new[] { batch, channels, side, side });

    // The lower half is redrawn.
    private static Tensor<float> Mask(int batch = 1, int side = Side) =>
        new(Enumerable.Range(0, batch * side * side).Select(i => i % (side * side) >= side * side / 2 ? 1f : 0f).ToArray(), new[] { batch, 1, side, side });

    private static UNetNoisePredictor<float> UNet(int inputChannels = 9, int contextDim = 0, int seed = 3)
    {
        var unet = new UNetNoisePredictor<float>(
            inputChannels: inputChannels, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
            attentionResolutions: new[] { 1 }, contextDim: contextDim, numHeads: 4, inputHeight: 8, seed: seed,
            attentionContextDims: contextDim > 0 ? null : new[] { -1 });
        // A U-Net starts with zero output layers; random weights let every part reach the prediction.
        var rng = RandomHelper.CreateSeededRandom(seed);
        var values = unet.GetParameters();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        unet.SetParameters(values);
        return unet;
    }

    private static CatVTONModel<float> Create(CatVTONOptions<float>? options = null, UNetNoisePredictor<float>? unet = null)
    {
        options ??= new CatVTONOptions<float>();
        options.Seed = 7;
        return new CatVTONModel<float>(options: options, predictor: unet ?? UNet(),
            vae: new StandardVAE<float>(inputChannels: 3, latentChannels: 4, baseChannels: 16, channelMultipliers: new[] { 1, 2 },
                numResBlocksPerLevel: 1, seed: 5), seed: 7);
    }

    private static DiffusionImageConditions<float> Images(int garment = 2) =>
        new() { SourceImage = Picture(1), ReferenceImage = Picture(garment), Mask = Mask() };

    private static float[] TryOn(CatVTONModel<float> model, DiffusionImageConditions<float> images, double? scale = null, int seed = 4) =>
        model.GenerateFromImages(images, string.Empty, numInferenceSteps: 2, guidanceScale: scale, seed: seed).ToArray();

    [Fact]
    public void Defaults_AreThePapers()
    {
        var options = new CatVTONOptions<float>();
        Assert.Equal(1e-5, options.LearningRate);
        Assert.Equal(10.0, options.DreamStrength);
        Assert.Equal(0.1, options.GarmentUnconditionalProbability);
        Assert.Equal(CatVTONTrainedLayers.SelfAttention, options.TrainedLayers);
        Assert.Equal(CatVTONGarmentPlacement.Beside, options.GarmentPlacement);
        Assert.Equal(2.5, Create().GuidanceScale);
    }

    /// <summary>
    /// Sec. 3.1 and Table 3: the denoiser has 815.45M weights (this one 815.55M, 0.01% more), the whole model 899.06M; Sec. 3.2:
    /// 49.57M are trained. The layers are only counted, never allocated.
    /// </summary>
    [Fact]
    public void FullSize_HasThePapersNumberOfWeights()
    {
        var model = new CatVTONModel<float>();
        var unet = Assert.IsType<UNetNoisePredictor<float>>(model.NoisePredictor);
        long all = unet.ParameterCount;
        Assert.InRange(all / 1e6, 815.45 * 0.9995, 815.45 * 1.0005);
        Assert.InRange(model.ParameterCount / 1e6, 899.06 * 0.9995, 899.06 * 1.0005);

        long outside = unet.LayersOutsideTransformers(selfAttentionOnly: true)
            .Cast<AiDotNet.Interfaces.ILayer<float>>().Sum(layer => (long)layer.ParameterCount);
        Assert.Equal(49.57, Math.Round((all - outside) / 1e6, 2));
    }

    /// <summary>Eq. 1: what lies under the mask can't reach the result; what lies outside does.</summary>
    [Fact]
    public void ThePictureUnderTheMask_IsNotRead()
    {
        var model = Create();
        var expected = TryOn(model, Images());

        var under = Images();
        var outside = Images();
        var source = Picture(1);
        float[] changedUnder = source.ToArray(), changedOutside = source.ToArray();
        for (int i = 0; i < changedUnder.Length; i++)
        {
            if (i % (Side * Side) >= Side * Side / 2) changedUnder[i] = 0.9f;
            else changedOutside[i] = 0.9f;
        }
        under.SourceImage = new Tensor<float>(changedUnder, source.Shape.ToArray());
        outside.SourceImage = new Tensor<float>(changedOutside, source.Shape.ToArray());
        Assert.Equal(expected, TryOn(model, under));
        Assert.NotEqual(expected, TryOn(model, outside));
    }

    [Theory]
    [InlineData(CatVTONGarmentPlacement.Beside)]
    [InlineData(CatVTONGarmentPlacement.Below)]
    public void TheGarmentReachesThePerson_AndTheResultHasThePersonsSize(CatVTONGarmentPlacement placement)
    {
        var model = Create(new CatVTONOptions<float> { GarmentPlacement = placement });
        var result = model.GenerateFromImages(Images(), string.Empty, numInferenceSteps: 2, seed: 4);
        Assert.Equal(new[] { 1, 3, Side, Side }, result.Shape.ToArray());
        Assert.NotEqual(result.ToArray(), TryOn(model, Images(garment: 9)));
        Assert.Equal(result.ToArray(), TryOn(model, Images()));
    }

    [Fact]
    public void Guidance_ChangesTheResult_AndOneTurnsItOff()
    {
        var model = Create();
        var plain = TryOn(model, Images(), scale: 1.0);
        Assert.Equal(plain, TryOn(model, Images(), scale: 0.0));
        Assert.Equal(TryOn(model, Images(), scale: 2.5), TryOn(model, Images()));
        Assert.NotEqual(plain, TryOn(model, Images(), scale: 2.5));
    }

    [Fact]
    public void WithoutAMask_TheEightChannelNetworkReadsPersonAndGarment()
    {
        var model = Create(unet: UNet(inputChannels: 8));
        var images = Images();
        Assert.Contains("Mask", Assert.Throws<ArgumentException>(() => TryOn(model, images)).Message);
        images.Mask = null;
        var expected = TryOn(model, images);
        images.SourceImage = Picture(12);
        Assert.NotEqual(expected, TryOn(model, images));
        images.SourceImage = Picture(1);
        images.ReferenceImage = Picture(12);
        Assert.NotEqual(expected, TryOn(model, images));
    }

    /// <summary>The stacked tensor of the builder means the same as the separate pictures.</summary>
    [Fact]
    public void Predict_TakesTheStackedPictures()
    {
        var options = new CatVTONOptions<float> { DefaultInferenceSteps = 2 };
        var model = Create(options);
        var stacked = Stack(Picture(1), Picture(2), Mask());
        var expected = model.GenerateFromImages(Images(), string.Empty, seed: options.Seed).ToArray();
        Assert.Equal(expected, model.Predict(stacked).ToArray());
        Assert.Contains("[batch, 7, height, width]", Assert.Throws<ArgumentException>(() => model.Predict(Picture(1))).Message);
    }

    [Theory]
    [InlineData(CatVTONTrainedLayers.SelfAttention)]
    [InlineData(CatVTONTrainedLayers.TransformerBlocks)]
    [InlineData(CatVTONTrainedLayers.WholeNetwork)]
    public void Training_ChangesOnlyTheChosenLayers(CatVTONTrainedLayers trained)
    {
        var model = Create(new CatVTONOptions<float> { TrainedLayers = trained, LearningRate = 1e-3 });
        var unet = (UNetNoisePredictor<float>)model.NoisePredictor;
        float[] Values(bool selfAttentionOnly) => unet.LayersOutsideTransformers(selfAttentionOnly)
            .Cast<AiDotNet.Interfaces.ILayer<float>>().SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        float[] outsideBlocks = Values(false), outsideAttention = Values(true), all = unet.GetParameters().ToArray();
        var vae = ((VAEModelBase<float>)model.VAE).GetParameters().ToArray();

        model.Train(null, Images(), Picture(1));

        Assert.NotEqual(all, unet.GetParameters().ToArray());
        Assert.Equal(vae, ((VAEModelBase<float>)model.VAE).GetParameters().ToArray());
        Assert.Equal(trained != CatVTONTrainedLayers.WholeNetwork, outsideBlocks.SequenceEqual(Values(false)));
        Assert.Equal(trained == CatVTONTrainedLayers.SelfAttention, outsideAttention.SequenceEqual(Values(true)));
    }

    /// <summary>
    /// DREAM with p = 0 replaces the noise e by 2e - e_theta in the sample and the target, so the loss at the start is that of
    /// the changed sample; a very large p gives plain training (Table 5's infinity).
    /// </summary>
    [Fact]
    public void Dream_FadesOutAsItsParameterGrows()
    {
        double Loss(double? strength)
        {
            var model = Create(new CatVTONOptions<float> { DreamStrength = strength, GarmentUnconditionalProbability = 0 });
            model.Train(null, Images(), Picture(1));
            return model.GetLastLoss();
        }

        double plain = Loss(null);
        Assert.True(plain > 0);
        Assert.Equal(plain, Loss(1e9), 5);
        Assert.True(Math.Abs(Loss(0) - plain) > 1e-3 * plain, "DREAM didn't change the training step.");
    }

    [Fact]
    public void DroppedGarments_TrainThePredictionWithoutOne()
    {
        double Loss(double probability, int garment)
        {
            var model = Create(new CatVTONOptions<float> { GarmentUnconditionalProbability = probability, DreamStrength = null });
            model.Train(null, Images(garment), Picture(1));
            return model.GetLastLoss();
        }

        Assert.NotEqual(Loss(0, 2), Loss(1, 2));
    }

    [Fact]
    public async Task Builder_Trains_Saves_Loads_AndClones()
    {
        var model = Create(new CatVTONOptions<float> { DefaultInferenceSteps = 2 });
        var before = ((UNetNoisePredictor<float>)model.NoisePredictor).GetParameters().ToArray();
        var pairs = Stack(Picture(1, 2), Picture(2, 2), Mask(2));
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 2, BatchSize = 2, UseEarlyStopping = false, InitialLearningRate = 1e-3
            });
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(pairs, Picture(1, 2)))
            .BuildAsync();
        Assert.NotEqual(before, ((UNetNoisePredictor<float>)model.NoisePredictor).GetParameters().ToArray());

        var input = Stack(Picture(1), Picture(2), Mask());
        var expected = model.Predict(input).ToArray();
        Assert.Equal(new[] { 1, 3, Side, Side }, model.Predict(input).Shape.ToArray());
        Assert.Equal(expected, ((CatVTONModel<float>)model.Clone()).Predict(input).ToArray());

        string path = Path.GetTempFileName();
        try
        {
            result.SaveModel(path);
            CatVTONModel<float>? target = null;
            AiModelResult<float, Tensor<float>, Tensor<float>>.LoadModel(path,
                _ => target = Create(new CatVTONOptions<float> { DefaultInferenceSteps = 2 }, UNet(seed: 8)));
            Assert.NotNull(target);
            Assert.Equal(expected, target?.Predict(input).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Training_OnLatents_ReadsTheStackedLatents()
    {
        var model = Create(new CatVTONOptions<float> { TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent, DefaultInferenceSteps = 2 });
        var person = Picture(1, side: 8, channels: 4);
        var stacked = Stack(person, Picture(2, side: 8, channels: 4), Mask(side: 8));
        model.Train(stacked, person);
        Assert.Equal(new[] { 1, 4, 8, 8 }, model.Predict(stacked).Shape.ToArray());
    }

    [Fact]
    public void WrongInputs_AreRefused()
    {
        var model = Create();
        DiffusionImageConditions<float> With(Action<DiffusionImageConditions<float>> change)
        {
            var images = Images();
            change(images);
            return images;
        }

        void Refused(string text, DiffusionImageConditions<float> images) =>
            Assert.Contains(text, Assert.Throws<ArgumentException>(() => TryOn(model, images)).Message);
        Refused("ReferenceImage", With(images => images.ReferenceImage = null));
        Refused("SourceImage", With(images => images.SourceImage = null));
        Refused("Mask", With(images => images.Mask = null));
        Refused("PoseImage", With(images => images.PoseImage = Picture(1)));
        Refused("size", With(images => images.ReferenceImage = Picture(2, side: 8)));
        Assert.Contains("reads no text", Assert.Throws<ArgumentException>(() => model.GenerateFromImages(Images(), "a red shirt")).Message);
        Assert.Throws<NotSupportedException>(() => model.GenerateFromText(string.Empty));
        Assert.Throws<NotSupportedException>(() => model.Inpaint(Picture(1), Mask(), string.Empty));
        Assert.Throws<NotSupportedException>(() => model.ImageToImage(Picture(1), string.Empty));
        Assert.Contains("9 channels", Assert.Throws<ArgumentException>(() => Create(unet: UNet(inputChannels: 4))).Message);
    }

    [Fact]
    public void WrongOptions_AreRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new CatVTONOptions<float> { GarmentUnconditionalProbability = 1.5 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new CatVTONOptions<float> { DreamStrength = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new CatVTONOptions<float> { TrainedLayers = (CatVTONTrainedLayers)9 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new CatVTONOptions<float> { GarmentPlacement = (CatVTONGarmentPlacement)9 }.Validate());
        Assert.Throws<InvalidOperationException>(() => new CatVTONOptions<float> { ImageGuidanceScale = 1.5 }.Validate());
        Assert.Throws<InvalidOperationException>(() => new CatVTONOptions<float> { PredictionType = DiffusionPredictionType.VPrediction }.Validate());
    }

    private static Tensor<float> Stack(params Tensor<float>[] pictures)
    {
        int batch = pictures[0].Shape[0], side = pictures[0].Shape[2];
        var values = Enumerable.Range(0, batch).SelectMany(b => pictures.SelectMany(picture =>
        {
            int length = picture.Length / batch;
            return picture.ToArray().Skip(b * length).Take(length);
        })).ToArray();
        return new Tensor<float>(values, new[] { batch, pictures.Sum(picture => picture.Shape[1]), side, side });
    }
}
