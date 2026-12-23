using System.Reflection;
using AiDotNet.Diffusion;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Testing;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// Every diffusion model, built from the generated test-scale options alone, must be small and must run a denoising
/// step.
/// </summary>
/// <remarks>
/// <para>
/// This is the path a generated sweep takes: it asks ModelTestScale for bounded DiffusionModelOptions and passes them to
/// the model's constructor, with no hand-built predictor or VAE. Before the size settings existed the options carried no
/// sizes, so every model came out at paper scale (Stable Diffusion's 860M-parameter U-Net, FLUX's 12B transformer) and
/// the sweeps had to skip the family or inject components by hand.
/// </para>
/// <para>
/// The input shape is the one the model's hand-written family test feeds it (ModelFamilyTests/Diffusion), which is
/// already the shape the model's noise predictor reads; a model without one gets a 16x16 latent of its own depth.
/// </para>
/// </remarks>
[Collection("FoundationScaleSerial")]
public class DiffusionTestScaleSweepTests
{
    /// <summary>The largest model the bounded options may build.</summary>
    /// <remarks>
    /// Text-conditioned predictors keep their encoder's cross-attention width (up to T5-XXL's 4096) because it is
    /// fixed by the encoder, not chosen for capacity, so a small FLUX still projects 4096-wide context. The largest
    /// such build is Imagen's three U-Nets (about 43M): every spatial transformer projects T5-XXL's 4096-wide context
    /// to keys and values, and the diffusers U-Net decoder has one more attended residual block per level than the
    /// encoder. Each model must also build fewer parameters than its own paper network (checked separately).
    /// </remarks>
    private const long MaxTestScaleParameters = 45_000_000;

    /// <summary>
    /// Denoiser input and output shapes for models whose family test feeds Predict a different tensor than the denoiser
    /// reads. Upscale-A-Video's family test feeds a low-resolution video; its 3D U-Net reads the four-channel latent
    /// concatenated with the three-channel noised low-resolution condition, [batch, 7, frames, height, width], and
    /// predicts the latent's noise. Its Transformer3D blocks require the text encoder's states, so the step goes
    /// through the predictor with a zero 77-token context of the predictor's width.
    /// </summary>
    private static readonly IReadOnlyDictionary<string, (int[] Input, int[] Output)> DenoiserShapes =
        new Dictionary<string, (int[] Input, int[] Output)>(StringComparer.Ordinal)
        {
            ["AiDotNet.Diffusion.SuperResolution.UpscaleAVideoModel"] = ([1, 7, 2, 16, 16], [1, 4, 2, 16, 16]),
        };

    /// <summary>
    /// Models whose fixed reference widths leave too little room under the cap at the shared test scale, with the
    /// smaller test-scale U-Net width each builds instead. Kolors keeps ChatGLM's 4096-to-2048 text projection
    /// (8.4M parameters at any U-Net width) and ControlNet-Union holds a second SDXL encoder; both keep SDXL's
    /// 2048-wide context, whose key and value projections scale with the U-Net width.
    /// </summary>
    private static readonly IReadOnlyDictionary<string, int> SmallerTestScaleBaseChannels =
        new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["AiDotNet.Diffusion.TextToImage.KolorsModel"] = 16,
            ["AiDotNet.Diffusion.Control.ControlNetUnionModel"] = 16,
        };

    public static IEnumerable<object[]> Models =>
        DiffusionModelCatalog.ModelTypes
            .Select(DiffusionModelCatalog.NameOf)
            .Where(name => !DiffusionModelCatalog.CannotBuild.ContainsKey(name) && !DiffusionModelCatalog.SizedElsewhere.ContainsKey(name))
            .Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Models))]
    public void TestScaleOptions_BuildASmallModelThatDenoises(string modelName)
    {
        var options = Assert.IsType<DiffusionModelOptions<float>>(
            ModelTestScale.CreateBoundedOptions(typeof(DiffusionModelOptions<float>)));
        Assert.NotNull(options.NoisePredictor.BaseChannels);
        Assert.NotNull(options.Vae.BaseChannels);
        if (SmallerTestScaleBaseChannels.TryGetValue(modelName, out int baseChannels))
            options.NoisePredictor.BaseChannels = baseChannels;

        using var model = DiffusionModelCatalog.Build(DiffusionModelCatalog.Find(modelName), options, boundOtherOptions: true);

        long paper = DiffusionModelCatalog.PaperParameterCounts[modelName];
        Assert.True(model.ParameterCount < paper,
            $"{modelName} built {model.ParameterCount} parameters from test-scale options, no fewer than its paper {paper}: "
            + "a predictor or VAE it builds ignores the size settings.");
        Assert.True(model.ParameterCount <= MaxTestScaleParameters,
            $"{modelName} built {model.ParameterCount} parameters from test-scale options (paper {paper}).");

        // The sizes live in the options, so a configuration copy is the same small network.
        using (var copy = (DiffusionModelBase<float>)model.Clone())
            Assert.Equal(model.ParameterCount, copy.ParameterCount);

        var (shape, expectedOutput) = DenoiserShapes.TryGetValue(modelName, out var declared)
            ? declared
            : (InputShapeFor(modelName, model), InputShapeFor(modelName, model));
        var noisy = new Tensor<float>(shape);
        var random = new Random(7);
        for (int i = 0; i < noisy.Length; i++)
            noisy[i] = (float)(random.NextDouble() * 2 - 1);

        if (model is LatentDiffusionModelBase<float> { MissingFromPaper: not null })
        {
            Assert.Throws<NotSupportedException>(() => model.PredictNoise(noisy, timestep: 1));
            return;
        }

        var predicted = DenoiserShapes.ContainsKey(modelName) && model is LatentDiffusionModelBase<float> latentModel
            ? latentModel.NoisePredictor.PredictNoise(
                noisy, 1, new Tensor<float>([1, 77, latentModel.NoisePredictor.ContextDimension]))
            : model.PredictNoise(noisy, timestep: 1);

        Assert.Equal(expectedOutput, predicted.Shape.ToArray());
        for (int i = 0; i < predicted.Length; i++)
            Assert.True(!float.IsNaN(predicted[i]) && !float.IsInfinity(predicted[i]), $"{modelName} predicted a non-finite value at {i}.");
    }

    [Fact]
    public void BoundedOptions_SetEverySizeToItsDeclaredTestValue()
    {
        var options = Assert.IsType<DiffusionModelOptions<float>>(
            ModelTestScale.CreateBoundedOptions(typeof(DiffusionModelOptions<float>)));

        Assert.Equal(32, options.NoisePredictor.BaseChannels);
        Assert.Equal(1, options.NoisePredictor.NumResBlocks);
        Assert.Equal(64, options.NoisePredictor.HiddenSize);
        Assert.Equal(1, options.NoisePredictor.NumLayers);
        Assert.Equal(1, options.NoisePredictor.NumSingleLayers);
        Assert.Equal(2, options.NoisePredictor.NumHeads);
        Assert.Equal(1, options.NoisePredictor.NumKeyValueHeads);
        Assert.Equal(1, options.NoisePredictor.NumTemporalLayers);
        Assert.Equal(32, options.Vae.BaseChannels);
        Assert.Equal(1, options.Vae.NumResBlocksPerLevel);
        Assert.Equal(1, options.Vae.NumTemporalLayers);
        Assert.Equal(64, options.ImageEncoder.HiddenSize);
        Assert.Equal(1, options.ImageEncoder.NumLayers);
        Assert.Equal(2, options.ImageEncoder.NumHeads);
    }

    private static int[] InputShapeFor(string modelName, DiffusionModelBase<float> model)
    {
        string simpleName = modelName.Substring(modelName.LastIndexOf('.') + 1);
        var fixture = typeof(DiffusionTestScaleSweepTests).Assembly.GetType(
            "AiDotNet.Tests.ModelFamilyTests.Diffusion." + simpleName + "Tests");
        var property = fixture?.GetProperty("InputShape", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
        if (fixture is not null && property is not null && !fixture.IsAbstract)
        {
            var instance = Activator.CreateInstance(fixture);
            if (property.GetValue(instance) is int[] declared)
                return declared;
        }

        int channels = model is LatentDiffusionModelBase<float> latent ? latent.LatentChannels : 3;
        return [1, channels, 16, 16];
    }
}
