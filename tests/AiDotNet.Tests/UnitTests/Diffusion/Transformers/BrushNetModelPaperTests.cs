using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>BrushNet against the official code, whose values tools/reference-data/brushnet_reference.py writes.</summary>
public class BrushNetModelPaperTests
{
    private const double Tolerance = 1e-9;
    private static readonly Lazy<JObject> Fixture = new(() =>
        JObject.Parse(File.ReadAllText(TextEncoderReference.FixturePath("brushnet_reference.json"))));

    [Theory]
    [InlineData("stable_diffusion")]
    [InlineData("stable_diffusion_xl")]
    public void Prediction_MatchesTheOfficialNetwork(string name)
    {
        var reference = Case(name);
        var (_, _, denoiser, options) = Networks(name);
        Same(reference, "prediction", Predict(501));
        options.ConditioningScale = 0.7;
        Same(reference, "scaled", Predict(501));
        options.GuessMode = true;
        Same(reference, "guessed", Predict(501));

        Tensor<double> Predict(int timestep) => denoiser.PredictNoise(Input(reference), timestep, Text(reference));
    }

    /// <summary>Before training the second network has the U-Net's weights and changes nothing.</summary>
    [Theory]
    [InlineData("stable_diffusion")]
    [InlineData("stable_diffusion_xl")]
    public void TheSecondNetwork_StartsAsTheOfficialOneDoes(string name)
    {
        var reference = Case(name);
        var unet = UNet(name);
        unet.LoadTorchWeights(Weights(1));
        var denoiser = new BrushNetNoisePredictor<double>(unet, new BrushNetOptions<double>());
        var branch = denoiser.GetSecondNetwork();
        Same(reference, "alone", unet.PredictNoise(Read(reference, "sample"), 501, Text(reference)));
        Assert.Equal(unet.PredictNoise(Read(reference, "sample"), 501, Text(reference)).ToArray(),
            denoiser.PredictNoise(Input(reference), 501, Text(reference)).ToArray());

        var parameters = Parameters(branch);
        var (names, waves) = Layout(name);
        var start = TextEncoderReference.Required<JObject>(reference, "start");
        int found = 0;
        for (int p = 0; p < parameters.Length; p++)
        {
            if (names[p].StartsWith("brushnet_", StringComparison.Ordinal))
            {
                Assert.All(parameters[p].ToArray(), value => Assert.Equal(0.0, value));
                continue;
            }
            found++;
            // The official code leaves this projection at its random start.
            if (!names[p].StartsWith("add_embedding.", StringComparison.Ordinal)) Summary(start, names[p], parameters[p], waves[p]);
        }
        Assert.Equal(start.Count, found);
    }

    [Theory]
    [InlineData("stable_diffusion")]
    [InlineData("stable_diffusion_xl")]
    public void LossAndGradients_MatchTheOfficialNetwork(string name)
    {
        var reference = Case(name);
        var engine = AiDotNetEngine.Current;
        var (_, branch, denoiser, options) = Networks(name);
        // Training ignores what the options say about generating.
        options.ConditioningScale = 0.3;
        options.GuessMode = true;
        var parameters = Parameters(branch);
        var (names, waves) = Layout(name);
        var expected = TextEncoderReference.Required<JObject>(reference, "gradients");
        Assert.Equal(expected.Count, parameters.Length);

        var timesteps = TextEncoderReference.Required<JArray>(reference, "timesteps").Select(t => (int)t);
        var embedding = engine.TensorConcatenate(timesteps.Select(t => denoiser.GetTimestepEmbedding(t))
            .Select(e => engine.Reshape(e, new[] { 1, e.Length })).ToArray(), 0);
        using var tape = new GradientTape<double>();
        var output = denoiser.PredictNoiseWithEmbedding(Input(reference), embedding, Text(reference));
        var difference = engine.TensorSubtract(output, Read(reference, "target"));
        var loss = engine.ReduceMean(engine.TensorMultiply(difference, difference), new[] { 0, 1, 2, 3 }, false);
        Near((double)TextEncoderReference.Required<JValue>(reference, "loss"), loss[0], "loss");
        var gradients = tape.ComputeGradients(loss, sources: parameters);
        for (int p = 0; p < parameters.Length; p++)
        {
            Assert.True(gradients.TryGetValue(parameters[p], out var gradient), $"{names[p]} has no gradient.");
            Summary(expected, names[p], gradient ?? throw new InvalidOperationException(names[p]), waves[p]);
        }
    }

    /// <summary>The published pipeline, with an identity in place of the VAE's network.</summary>
    [Theory]
    [InlineData("drawn", 1.0, 0.0, 1.0, false, true)]
    [InlineData("drawn_part", 0.6, 0.25, 0.75, false, true)]
    [InlineData("drawn_guessing", 1.0, 0.0, 1.0, true, true)]
    [InlineData("drawn_mean", 1.0, 0.0, 1.0, false, false)]
    public void Inpainting_MatchesTheOfficialPipeline(string output, double scale, double start, double end, bool guess, bool sampled)
    {
        var reference = Case("stable_diffusion");
        var (_, _, denoiser, options) = Networks("stable_diffusion");
        options.ConditioningScale = scale;
        options.ConditioningStart = start;
        options.ConditioningEnd = end;
        options.GuessMode = guess;
        var settings = new DiffusionInpaintingOptions();
        Assert.True(settings.SampleMaskedImage);
        settings.SampleMaskedImage = sampled;
        var model = new Pipeline(denoiser, new[] { Read(reference, "pipeline_noise"), Read(reference, "pipeline_draw") },
            Read(reference, "pipeline_prompt"), Read(reference, "pipeline_negative"), settings);
        var drawn = model.GenerateFromImages(
            new DiffusionImageConditions<double> { SourceImage = Read(reference, "pipeline_image"), Mask = Read(reference, "pipeline_mask") },
            "prompt", "negative", numInferenceSteps: 4, guidanceScale: 7.5);

        // The pipeline returned latents; decoding only undoes the scale.
        var expected = Read(reference, "pipeline_" + output).ToArray();
        double error = drawn.ToArray().Zip(expected, (a, e) => Math.Abs(a * Pipeline.Scale - e)).Max();
        Assert.True(error < 1e-8, $"The largest difference is {error:R}.");
    }

    private sealed class Pipeline : LatentDiffusionModelBase<double>
    {
        public const double Scale = 0.18215;
        private readonly BrushNetNoisePredictor<double> _denoiser;
        private readonly Queue<Tensor<double>> _draws;
        private readonly IdentityVae _vae = new();
        private readonly TwoTexts _texts;

        public Pipeline(BrushNetNoisePredictor<double> denoiser, Tensor<double>[] draws, Tensor<double> prompt, Tensor<double> negative,
            DiffusionInpaintingOptions inpainting)
            : base(new DiffusionModelOptions<double> { Inpainting = inpainting }, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion())) =>
            (_denoiser, _draws, _texts) = (denoiser, new Queue<Tensor<double>>(draws), new TwoTexts(prompt, negative));

        public override IVAEModel<double> VAE => _vae;
        public override INoisePredictor<double> NoisePredictor => _denoiser;
        public override IConditioningModule<double>? Conditioner => _texts;
        public override int LatentChannels => 4;

        protected override Tensor<double> SampleNoiseTensor(int[] shape, Random rng) => _draws.Dequeue();
    }

    private sealed class IdentityVae : VAEModelBase<double>
    {
        public override int InputChannels => 4;
        public override int LatentChannels => 4;
        public override int DownsampleFactor => 1;
        public override double LatentScaleFactor => Pipeline.Scale;
        public override Tensor<double> Encode(Tensor<double> image, bool sampleMode = true) => image;
        public override (Tensor<double> Mean, Tensor<double> LogVariance) EncodeWithDistribution(Tensor<double> image) =>
            (image, Tensor<double>.CreateDefault(image.Shape.ToArray(), -2.0));
        public override Tensor<double> Decode(Tensor<double> latent) => latent;
        protected override Vector<double> GetParameterGradients() => new(0);
    }

    private sealed class TwoTexts : IConditioningModule<double>
    {
        private readonly Tensor<double> _prompt, _negative;

        public TwoTexts(Tensor<double> prompt, Tensor<double> negative) => (_prompt, _negative) = (prompt, negative);

        public int EmbeddingDimension => 8;
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 3;
        public Tensor<double> Encode(Tensor<double> input) => EncodeText(input);
        public Tensor<double> EncodeText(Tensor<double> tokenIds, Tensor<double>? attentionMask = null) =>
            tokenIds.ToArray()[0] > 0 ? _prompt : _negative;
        public Tensor<double> GetPooledEmbedding(Tensor<double> sequenceEmbeddings) => new(new[] { 1, 1 });
        public Tensor<double> GetUnconditionalEmbedding(int batchSize) => _negative;
        public Tensor<double> Tokenize(string text) => new(new[] { 1, 1 }, new Vector<double>(new[] { text == "prompt" ? 1.0 : 0.0 }));
        public Tensor<double> TokenizeBatch(string[] texts) => throw new NotSupportedException();
    }

    /// <summary>The size of the published network: Stable Diffusion 1.5, the official BrushNet made from it, and the VAE.</summary>
    [Fact]
    public void TheDefaultModel_HasThePublishedSize() =>
        Assert.Equal(859520964L + 618830080L + 83653863L, new BrushNetModel<float>().ParameterCount);

    private static JObject Case(string name) => TextEncoderReference.Required<JObject>(Fixture.Value, name);

    private static UNetNoisePredictor<double> UNet(string name) => name == "stable_diffusion"
        ? new(inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocks: 1,
            attentionResolutions: [1], contextDim: 8, numHeads: 2, inputHeight: 8, seed: 1)
        : new(inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocks: 1,
            attentionResolutions: [2], contextDim: 8, numHeads: 2, inputHeight: 8, seed: 1,
            transformerLayersPerBlock: [1, 2], addEmbeddingInputDim: 160);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACopyOfTheDenoiser_PredictsTheSame_AndIsIndependent(bool secondNetworkHasWeights)
    {
        const string name = "stable_diffusion";
        var reference = Case(name);
        var (unet, _, denoiser, options) = Networks(name);
        if (!secondNetworkHasWeights) denoiser = new BrushNetNoisePredictor<double>(unet, options);
        options.ConditioningScale = 0.5;

        var copy = Assert.IsType<BrushNetNoisePredictor<double>>(denoiser.DeepCopy());
        double[] Predict(BrushNetNoisePredictor<double> network) =>
            network.PredictNoise(Input(reference), 501, Text(reference)).ToArray();
        var expected = Predict(denoiser);
        Assert.Equal(expected, Predict(copy));

        // Its own options, U-Net and second network, and the second network speaks to the copy's U-Net.
        options.ConditioningScale = 1.0;
        Assert.Equal(expected, Predict(copy));
        options.ConditioningScale = 0.5;
        copy.GetSecondNetwork().LoadTorchWeights(Weights(5));
        copy.GetTextToImageNetwork().LoadTorchWeights(Weights(7));
        Assert.NotEqual(expected, Predict(copy));
        Assert.Equal(expected, Predict(denoiser));
    }

    private static (UNetNoisePredictor<double> UNet, BrushNetBranch<double> Branch, BrushNetNoisePredictor<double> Denoiser, BrushNetOptions<double> Options)
        Networks(string name)
    {
        var unet = UNet(name);
        unet.LoadTorchWeights(Weights(1));
        var options = new BrushNetOptions<double>();
        var denoiser = new BrushNetNoisePredictor<double>(unet, options);
        denoiser.GetSecondNetwork().LoadTorchWeights(Weights(3));
        return (unet, denoiser.GetSecondNetwork(), denoiser, options);
    }

    // The script's fill().
    private static TorchTensorSource Weights(int seed) => TorchTensorSource.Generated((name, shape, offset, values) =>
    {
        double fan = Math.Sqrt(shape.Skip(1).Aggregate(1, (count, size) => count * size));
        for (int i = 0; i < values.Length; i++) values[i] = 0.4 * Wave(name, offset + i, seed) / fan;
    });

    private static double Wave(string name, long index, int seed) =>
        Math.Sin(0.7 * index + name.Select((c, i) => (int)c * (i + 1)).Sum() % 1000 / 100.0 + seed);

    /// <summary>The published name of every parameter and the wave of the script's summary(), laid out as the parameter is.</summary>
    private static (string[] Names, double[][] Waves) Layout(string name)
    {
        var names = new List<string>();
        double[][] Load(TorchTensorSource source)
        {
            var branch = new BrushNetBranch<double>(UNet(name));
            branch.LoadTorchWeights(source);
            return Parameters(branch).Select(chunk => chunk.ToArray()).ToArray();
        }
        var marks = Load(TorchTensorSource.Generated((tensor, _, _, values) =>
        {
            int index = names.IndexOf(tensor);
            if (index < 0)
            {
                index = names.Count;
                names.Add(tensor);
            }
            values.Fill(index);
        }));
        var waves = Load(TorchTensorSource.Generated((tensor, _, offset, values) =>
        {
            for (int i = 0; i < values.Length; i++) values[i] = Wave(tensor, offset + i, 5);
        }));
        return (marks.Select((mark, p) => mark.Distinct().Count() == 1 ? names[(int)mark[0]]
            : throw new InvalidOperationException($"Parameter {p} of {marks.Length} [{mark.Length}]: {string.Join(", ", mark.Distinct().Take(5))}; {names.Count} names")).ToArray(), waves);
    }

    // The tensors training changes, not the copies GetParameterChunks gives.
    private static Tensor<double>[] Parameters(BrushNetBranch<double> branch)
    {
        branch.EnsureInitialized();
        foreach (var layer in branch.AllLayers) ((LayerBase<double>)layer).MaterializeParameters();
        return AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(branch.AllLayers).ToArray();
    }

    private static void Summary(JObject reference, string name, Tensor<double> actual, double[] wave)
    {
        var expected = TextEncoderReference.Required<JArray>(reference, name);
        var values = actual.ToArray();
        Assert.Equal(wave.Length, values.Length);
        Near((double)expected[0], values.Zip(wave, (v, w) => v * w).Sum(), name);
        Near((double)expected[1], values.Sum(v => v * v), $"{name}, sum of squares");
    }

    private static Tensor<double> Read(JObject reference, string name)
    {
        var tensor = TextEncoderReference.Required<JObject>(reference, name);
        return new Tensor<double>(TextEncoderReference.Values(tensor, "shape").Select(v => (int)v).ToArray(),
            new Vector<double>(TextEncoderReference.Values(tensor, "values")));
    }

    // The mask of an inpainting model says what is drawn, the official BrushNet's what is kept.
    private static Tensor<double> Input(JObject reference)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorConcatenate(
            new[] { Read(reference, "sample"), engine.ScalarMinusTensor(1.0, Read(reference, "kept")), Read(reference, "masked") }, 1);
    }

    private static Tensor<double> Text(JObject reference)
    {
        var text = Read(reference, "text");
        if (reference["pooled"] is not null) PooledText<double>.Attach(text, Read(reference, "pooled"));
        return text;
    }

    private static void Same(JObject reference, string name, Tensor<double> actual) =>
        TextEncoderReference.Same(Read(reference, name).ToArray(), actual, name, Tolerance);

    private static void Near(double expected, double actual, string what) =>
        Assert.True(Math.Abs(expected - actual) < Tolerance, $"{what}: expected {expected:R}, got {actual:R}");
}
