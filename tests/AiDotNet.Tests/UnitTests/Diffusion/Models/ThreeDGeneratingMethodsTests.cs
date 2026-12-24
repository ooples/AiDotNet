using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Models;

/// <summary>
/// Calls every generating method of every 3D diffusion model. Each call must return a result its network made, or throw a
/// <see cref="NotSupportedException"/> that names the model and a method that works. An empty shape is a failure.
/// </summary>
public class ThreeDGeneratingMethodsTests
{
    private const int ImageSize = 32;

    private static UNetNoisePredictor<double> UNet(int inputs = 4, int outputs = 4, int context = 768) => new(
        inputChannels: inputs, outputChannels: outputs, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
        numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: context, numHeads: 4, inputHeight: 16, seed: 1);

    private static StandardVAE<double> Vae(params int[] multipliers) => new(
        inputChannels: 3, latentChannels: 4, baseChannels: 16,
        channelMultipliers: multipliers.Length == 0 ? new[] { 1, 2 } : multipliers,
        numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 1);

    private static DiTNoisePredictor<double> DiT(int channels, int context) => new(
        inputChannels: channels, hiddenSize: 32, numLayers: 1, numHeads: 2, patchSize: 1, contextDim: context,
        latentSpatialSize: 8, seed: 1);

    private static ThreeDDiffusionModelBase<double> Create(string name) => name switch
    {
        "DreamGaussianModel" => new DreamGaussianModel<double>(unet: UNet(), vae: Vae(), conditioner: new WaveText(768)),
        "Instant3DModel" => new Instant3DModel<double>(unet: UNet(context: 1024), vae: Vae(), conditioner: new WaveText(1024)),
        "LGMModel" => new LGMModel<double>(unet: UNet(16, 14), vae: Vae(), conditioner: new WaveText(768)),
        "One2345Model" => new One2345Model<double>(unet: UNet(8), vae: Vae(), conditioner: new WaveText(768)),
        "SyncDreamerModel" => new SyncDreamerModel<double>(unet: UNet(), vae: Vae(), conditioner: new WaveText(768)),
        "TripoSRModel" => new TripoSRModel<double>(transformer: DiT(4, 768), vae: Vae(), conditioner: new WaveText(768)),
        "Wonder3DModel" => new Wonder3DModel<double>(unet: UNet(), vae: Vae(), conditioner: new WaveText(768)),
        "Magic3DModel" => new Magic3DModel<double>(
            coarseUnet: UNet(3, 3), fineUnet: UNet(), vae: Vae(), conditioner: new WaveText(768)),
        "MVDreamModel" => new MVDreamModel<double>(
            multiViewUNet: new MultiViewUNet<double>(
                inputChannels: 4, outputChannels: 4, baseChannels: 32, numViews: 2, contextDim: 1024, seed: 1),
            imageVAE: Vae(1, 1, 2, 2), textConditioner: new WaveText(1024)),
        "PointEModel" => new PointEModel<double>(
            pointCloudPredictor: DiT(6, 1024), conditioner: new WaveText(1024), useTwoStage: false),
        "ShapEModel" => new ShapEModel<double>(latentPredictor: DiT(1024, 1024), conditioner: new WaveText(1024)),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No small version of this model.")
    };

    /// <summary>The shared methods that run each model's network; every other shared method must say it can't.</summary>
    private static readonly Dictionary<string, string[]> Working = new()
    {
        ["DreamGaussianModel"] = new[] { "ScoreDistillation" },
        ["Instant3DModel"] = Array.Empty<string>(),
        ["LGMModel"] = Array.Empty<string>(),
        ["One2345Model"] = Array.Empty<string>(),
        ["SyncDreamerModel"] = Array.Empty<string>(),
        ["TripoSRModel"] = Array.Empty<string>(),
        ["Wonder3DModel"] = Array.Empty<string>(),
        ["Magic3DModel"] = new[] { "ScoreDistillation" },
        ["MVDreamModel"] = new[] { "ScoreDistillation" },
        ["PointEModel"] = new[] { "PointCloud" },
        ["ShapEModel"] = Array.Empty<string>() // its three working methods need a latent with a surface: tested below
    };

    private static readonly string[] TextAndImageMethods =
        { "PointCloud", "Mesh", "ImageTo3D", "NovelViews", "ScoreDistillation", "Color" };

    public static IEnumerable<object[]> Calls() =>
        from model in Working.Keys
        from method in TextAndImageMethods
        where !(model == "ShapEModel" && (method is "PointCloud" or "Mesh" or "ImageTo3D")) // tested below
        where !(model == "MVDreamModel" && method == "ImageTo3D") // tested by MVDream_ImageTo3D
        select new object[] { model, method };

    private static double[] Call(ThreeDDiffusionModelBase<double> model, string method) => method switch
    {
        "PointCloud" => model.GeneratePointCloud("a chair", numPoints: 8, numInferenceSteps: 2, seed: 3).ToArray(),
        "Mesh" => model.GenerateMesh("a chair", resolution: 4, numInferenceSteps: 2, seed: 3).Vertices.ToArray(),
        "ImageTo3D" => model.ImageTo3D(Wave(1, 3, ImageSize, ImageSize), 2, 2, 3.0, 3).Vertices.ToArray(),
        "NovelViews" => model.SynthesizeNovelViews(
            Wave(1, 3, ImageSize, ImageSize), new[] { (0.5, 0.1) }, 2, 3.0, 3)[0].ToArray(),
        "ScoreDistillation" => model.ComputeScoreDistillationGradients(
            Wave(2, 3, ImageSize, ImageSize), "a chair", 500).ToArray(),
        "Color" => model.ColorizePointCloud(Wave(1, 8, 3), "a chair", 2, 3).ToArray(),
        _ => throw new ArgumentOutOfRangeException(nameof(method), method, "Unknown method.")
    };

    [Theory]
    [MemberData(nameof(Calls))]
    public void GeneratingMethod_ReturnsAResultOfTheNetworkOrSaysItCannot(string name, string method)
    {
        using var model = Create(name);
        if (Working[name].Contains(method))
        {
            Call(model, method); // builds layers that wait for their first input
            Train(model.NoisePredictor);
            AssertNotConstant(Call(model, method));
            return;
        }

        var error = Assert.Throws<NotSupportedException>(() => Call(model, method));
        if (method == "ImageTo3D")
        {
            // Some models have their own text here; each names the method to use.
            Assert.True(error.Message.IndexOf("use ", StringComparison.OrdinalIgnoreCase) >= 0, error.Message);
            return;
        }

        Assert.StartsWith(name + " can't ", error.Message);
        Assert.Contains("Model.", error.Message); // a method that works
    }

    [Fact]
    public void EveryConcrete3DModel_IsCovered()
    {
        var models = typeof(ThreeDDiffusionModelBase<>).Assembly.GetTypes()
            .Where(type => type is { IsClass: true, IsAbstract: false } && Is3D(type))
            .Select(type => type.Name.Split('`')[0]).OrderBy(name => name, StringComparer.Ordinal);
        Assert.Equal(Working.Keys.OrderBy(name => name, StringComparer.Ordinal), models);
    }

    private static bool Is3D(Type type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(ThreeDDiffusionModelBase<>))
                return true;
        return false;
    }

    [Theory]
    [InlineData("DreamGaussianModel", "renderer")]
    [InlineData("Instant3DModel", "reconstruction network")]
    [InlineData("LGMModel", "four-view input")]
    [InlineData("One2345Model", "surface reconstruction")]
    [InlineData("SyncDreamerModel", "multi-view volume")]
    [InlineData("TripoSRModel", "triplane decoder")]
    [InlineData("Wonder3DModel", "normal maps")]
    public void UnfinishedModel_NamesTheMissingPart(string name, string missing)
    {
        using var model = Create(name);
        Assert.False(model.SupportsPointCloud || model.SupportsMesh || model.SupportsTexture || model.SupportsNovelView);
        Assert.Contains(missing, Assert.Throws<NotSupportedException>(() => Call(model, "Mesh")).Message);
        Assert.Contains(missing, Assert.Throws<NotSupportedException>(() => Call(model, "PointCloud")).Message);
    }

    [Fact]
    public void MVDream_NewViews_ComeFromTheNetwork_AndNoShapeIsMadeUp()
    {
        using var model = (MVDreamModel<double>)Create("MVDreamModel");
        var image = Wave(1, 3, 128, 128); // its flattened latent has the network's context width, 1024
        foreach (var view in model.GenerateNovelViewsFromImage(image, 2, 1, 1.0, 3)) AssertNotConstant(view.ToArray());

        var error = Assert.Throws<NotSupportedException>(() => model.ImageTo3D(image, 2, 1, 1.0, 3));
        Assert.Contains("ShapEModel.ImageTo3D", error.Message);
        Assert.False(model.SupportsMesh);
    }

    [Theory]
    [InlineData(SurfaceReconstructionMethod.Poisson)]
    [InlineData(SurfaceReconstructionMethod.BallPivoting)]
    [InlineData(SurfaceReconstructionMethod.MarchingCubes)]
    [InlineData(SurfaceReconstructionMethod.AlphaShape)]
    public void PointCloudToMesh_SaysTheMethodIsNotImplemented(SurfaceReconstructionMethod method)
    {
        using var model = Create("PointEModel");
        var error = Assert.Throws<NotSupportedException>(() => model.PointCloudToMesh(Wave(1, 8, 3), method));
        Assert.Contains(method.ToString(), error.Message);
        Assert.Contains("ShapEModel.GenerateMesh", error.Message);
    }

    [Theory]
    [InlineData(FrameInterpolationMethod.OpticalFlow)]
    [InlineData(FrameInterpolationMethod.Diffusion)]
    public void UnimplementedInterpolation_SaysSo_AndTheDefaultBlends(FrameInterpolationMethod method)
    {
        using var model = new AiDotNet.Diffusion.Video.AnimateDiffModel<double>(unet: UNet(), vae: Vae());
        var video = Wave(1, 2, 3, 8, 8);
        var error = Assert.Throws<NotSupportedException>(
            () => model.InterpolateFrames(video, 30, method));
        Assert.Contains("Blend", error.Message);
        var blended = model.InterpolateFrames(video, 30, FrameInterpolationMethod.Blend);
        Assert.True(blended.Shape[1] > 2);
        Assert.Equal(blended.ToArray(), model.InterpolateFrames(video, 30).ToArray());
        IVideoDiffusionModel<double> throughInterface = model;
        Assert.Equal(blended.ToArray(), throughInterface.InterpolateFrames(video, 30).ToArray());
    }

    [Fact]
    public void MVDream_GenerateMultiView_ReturnsViews()
    {
        using var model = (MVDreamModel<double>)Create("MVDreamModel");
        var views = model.GenerateMultiView("a chair", numViews: 2, numInferenceSteps: 1, guidanceScale: 1.0, seed: 3);
        Assert.Equal(2, views.Length);
        foreach (var view in views) AssertNotConstant(view.ToArray());
    }

    [Fact]
    public void PointE_GenerateFromImage_ReturnsPoints()
    {
        using var model = (PointEModel<double>)Create("PointEModel");
        AssertNotConstant(model.GenerateFromImage(Wave(1, 3, 128, 128), numPoints: 8, numInferenceSteps: 2, seed: 3).ToArray());
    }

    [Fact]
    public void PointE_ConvertToMesh_SaysItCannot()
    {
        using var model = (PointEModel<double>)Create("PointEModel");
        var error = Assert.Throws<NotSupportedException>(() => model.ConvertToMesh(Wave(1, 8, 6)));
        Assert.Contains("ShapEModel.GenerateMesh", error.Message);
    }

    [Fact]
    public void ShapE_Latents_ComeFromTheNetwork()
    {
        using var model = (ShapEModel<double>)Create("ShapEModel");
        var before = model.GenerateLatent("a chair", numInferenceSteps: 2, seed: 3).ToArray();
        AssertNotConstant(before);
        Train(model.NoisePredictor);
        Assert.NotEqual(before, model.GenerateLatent("a chair", numInferenceSteps: 2, seed: 3).ToArray());

        // The mesh is the surface of that latent, never a placeholder.
        var latent = model.GenerateLatent("a chair", numInferenceSteps: 2, guidanceScale: 3.0, seed: 3);
        var expected = model.ExtractMesh(latent, 8).Vertices.ToArray();
        var mesh = model.GenerateMesh("a chair", resolution: 8, numInferenceSteps: 2, guidanceScale: 3.0, seed: 3);
        Assert.Equal(expected, mesh.Vertices.ToArray());
    }

    private static void AssertNotConstant(double[] values)
    {
        Assert.NotEmpty(values);
        Assert.All(values, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.Contains(values, value => Math.Abs(value - values[0]) > 1e-12);
    }

    /// <summary>Moves every weight, so a last layer that starts at zero doesn't hide the network.</summary>
    private static void Train(INoisePredictor<double> network)
    {
        var weights = network.GetParameters();
        for (int i = 0; i < weights.Length; i++) weights[i] += 0.01 * Math.Sin(1.7 * i);
        network.SetParameters(weights);
    }

    private static Tensor<double> Wave(params int[] shape)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = Math.Sin(0.37 * i);
        return tensor;
    }

    /// <summary>A text encoder whose prompt and empty prompt differ.</summary>
    private sealed class WaveText : IConditioningModule<double>
    {
        private readonly int _width;

        public WaveText(int width) => _width = width;

        public int EmbeddingDimension => _width;
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 2;
        public Tensor<double> Encode(Tensor<double> input) => EncodeText(input);
        public Tensor<double> EncodeText(Tensor<double> tokenIds, Tensor<double>? attentionMask = null) => Wave(1, 2, _width);
        public Tensor<double> GetPooledEmbedding(Tensor<double> sequenceEmbeddings) => new(new[] { 1, _width });
        public Tensor<double> GetUnconditionalEmbedding(int batchSize) => new(new[] { batchSize, 2, _width });
        public Tensor<double> Tokenize(string text) => new(new[] { 1, 2 });
        public Tensor<double> TokenizeBatch(string[] texts) => throw new NotSupportedException();
    }
}
