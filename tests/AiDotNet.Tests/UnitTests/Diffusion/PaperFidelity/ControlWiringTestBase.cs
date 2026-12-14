using AiDotNet.Diffusion;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// The checks every control model's control path must pass: the control image reaches the prediction and the generated
/// image, a zero-initialized control path leaves the base prediction unchanged, and the control weights are part of
/// the model, so clone and serialization carry them.
/// </summary>
/// <remarks>Each model's test class builds a small model and says how to drive its control path.</remarks>
public abstract class ControlWiringTestBase
{
    /// <summary>A small model with a fixed seed.</summary>
    internal abstract DiffusionModelBase<float> CreateModel();

    /// <summary>The control module's weights.</summary>
    internal abstract IParameterSource<float> ControlWeights(DiffusionModelBase<float> model);

    /// <summary>Predicts noise with the control path reading <paramref name="control"/> at <paramref name="strength"/>.</summary>
    internal abstract Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength);

    /// <summary>Generates an image with one denoising step and the control path reading <paramref name="control"/>.</summary>
    internal abstract Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control);

    /// <summary>The shape of the noise predictor's input.</summary>
    internal abstract int[] LatentShape { get; }

    /// <summary>The shape of a control image for <see cref="LatentShape"/>.</summary>
    internal abstract int[] ControlShape { get; }

    /// <summary>Whether the paper starts the control path at zero (zero convolutions or zero linear layers).</summary>
    internal virtual bool ZeroInitialized => true;

    internal Tensor<float> Latent(int seed) => Random(LatentShape, seed);

    /// <summary>A stripe pattern: vertical or horizontal lines, in every channel.</summary>
    internal Tensor<float> Control(bool vertical)
    {
        var shape = ControlShape;
        var map = new Tensor<float>(shape);
        for (int c = 0; c < shape[1]; c++)
            for (int y = 0; y < shape[2]; y++)
                for (int x = 0; x < shape[3]; x++)
                    map[0, c, y, x] = ((vertical ? x : y) % 8) < 2 ? 1f : 0f;
        return map;
    }

    internal static Tensor<float> Random(int[] shape, int seed)
    {
        var tensor = new Tensor<float>(shape);
        var random = new System.Random(seed);
        var values = new float[tensor.Length];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return new Tensor<float>(shape, new Vector<float>(values));
    }

    /// <summary>Moves every weight away from its initial value, as training would, so zero layers become non-zero.</summary>
    internal static void SetTrainedLikeWeights(DiffusionModelBase<float> model) =>
        ControlNetResidualInjectionTests.SetTrainedLikeWeights(model);

    private static Tensor<float> BasePrediction(DiffusionModelBase<float> model, Tensor<float> latent) =>
        ((ILatentDiffusionModel<float>)model).NoisePredictor.PredictNoise(latent, 10, null);

    private static double LargestGap(Tensor<float> a, Tensor<float> b)
    {
        var x = a.ToArray();
        var y = b.ToArray();
        Assert.Equal(x.Length, y.Length);
        double largest = 0;
        for (int i = 0; i < x.Length; i++) largest = System.Math.Max(largest, System.Math.Abs(x[i] - y[i]));
        return largest;
    }

    private static void AssertFinite(Tensor<float> tensor) =>
        Assert.All(tensor.ToArray(), v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

    [Fact]
    public void ControlImage_ChangesThePrediction()
    {
        var model = CreateModel();
        SetTrainedLikeWeights(model);
        var latent = Latent(1);

        var vertical = PredictWithControl(model, latent, Control(vertical: true), 1.0);
        var horizontal = PredictWithControl(model, latent, Control(vertical: false), 1.0);

        AssertFinite(vertical);
        AssertFinite(horizontal);
        Assert.True(LargestGap(vertical, horizontal) > 1e-6, "Two different control images gave the same prediction.");
        Assert.True(LargestGap(vertical, BasePrediction(model, latent)) > 1e-6, "The control did not change the prediction.");
    }

    [Fact]
    public void ControlImage_ChangesTheGeneratedImage()
    {
        var model = CreateModel();
        SetTrainedLikeWeights(model);

        var vertical = GenerateWithControl(model, Control(vertical: true));
        var horizontal = GenerateWithControl(model, Control(vertical: false));

        AssertFinite(vertical);
        AssertFinite(horizontal);
        Assert.True(LargestGap(vertical, horizontal) > 1e-6, "Two different control images generated the same image.");
    }

    /// <summary>
    /// Moves only the noise predictor off its initialization, as a pretrained base would be, leaving the control path
    /// fresh. A fresh predictor's output layer starts at zero, which would make every comparison trivially equal.
    /// </summary>
    internal static void SetPretrainedBase(DiffusionModelBase<float> model)
    {
        var predictor = ((ILatentDiffusionModel<float>)model).NoisePredictor;
        var weights = predictor.GetParameters();
        var moved = new float[weights.Length];
        for (int i = 0; i < moved.Length; i++) moved[i] = weights[i] + 0.05f * (float)System.Math.Sin(i * 0.37 + 1.0);
        predictor.SetParameters(new Vector<float>(moved));
    }

    [Fact]
    public void FreshControlPath_LeavesTheBasePredictionUnchanged_WhereThePaperZeroInitializesIt()
    {
        var model = CreateModel();
        SetPretrainedBase(model);
        var latent = Latent(2);
        var plain = BasePrediction(model, latent).ToArray();
        Assert.Contains(plain, v => v != 0f);
        var controlled = PredictWithControl(model, latent, Control(vertical: true), 1.0).ToArray();

        if (ZeroInitialized)
        {
            // The controlled path runs the base exactly as its own prediction does (same inference mode), and the
            // zero-initialized control adds exactly zero.
            Assert.Equal(plain, controlled);
        }
        else
        {
            // Without zero initialization the control acts from the start, and a strength of zero turns it off exactly.
            Assert.NotEqual(plain, controlled);
            Assert.Equal(plain, PredictWithControl(model, latent, Control(vertical: true), 0.0).ToArray());
        }
    }

    [Fact]
    public void ZeroStrength_LeavesTheBasePredictionExactlyUnchanged()
    {
        var model = CreateModel();
        SetTrainedLikeWeights(model);
        var latent = Latent(8);
        Assert.Equal(
            BasePrediction(model, latent).ToArray(),
            PredictWithControl(model, latent, Control(vertical: true), 0.0).ToArray());
    }

    [Fact]
    public void ControlWeights_ArePartOfTheModelsParameters()
    {
        var model = CreateModel();
        var control = ControlWeights(model);
        Assert.True(control.ParameterCount > 0);
        Assert.Equal(model.ParameterCount, model.GetParameters().Length);

        // Setting the model's parameters reaches the control weights.
        var before = control.GetParameters().ToArray();
        SetTrainedLikeWeights(model);
        Assert.NotEqual(before, control.GetParameters().ToArray());
    }

    [Fact]
    public void Clone_CarriesTheControlWeights()
    {
        var model = CreateModel();
        SetTrainedLikeWeights(model);
        var clone = Assert.IsAssignableFrom<DiffusionModelBase<float>>(model.Clone());

        Assert.Equal(ControlWeights(model).GetParameters().ToArray(), ControlWeights(clone).GetParameters().ToArray());
        var latent = Latent(3);
        var control = Control(vertical: true);
        Assert.Equal(
            PredictWithControl(model, latent, control, 1.0).ToArray(),
            PredictWithControl(clone, latent, control, 1.0).ToArray());
    }

    [Fact]
    public void SerializeRoundTrip_CarriesTheControlWeights()
    {
        var model = CreateModel();
        SetTrainedLikeWeights(model);
        var restored = CreateModel();

        restored.Deserialize(model.Serialize());

        Assert.Equal(ControlWeights(model).GetParameters().ToArray(), ControlWeights(restored).GetParameters().ToArray());
        var latent = Latent(4);
        var control = Control(vertical: true);
        Assert.Equal(
            PredictWithControl(model, latent, control, 1.0).ToArray(),
            PredictWithControl(restored, latent, control, 1.0).ToArray());
    }
}
