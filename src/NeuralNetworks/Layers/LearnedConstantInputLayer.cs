using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Helpers;

using AiDotNet.NeuralNetworks;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A learned constant feature map, repeated for every sample of the batch: the input of StyleGAN's
/// synthesis network (Karras et al. 2019, sec. 2: "we start from a learned constant input").
/// </summary>
/// <remarks>
/// <para>
/// The layer ignores the values of its input and reads only the batch size from its leading axis; the
/// output is the learned [Channels, Height, Width] tensor repeated to [batch, Channels, Height, Width].
/// </para>
/// <para><b>For Beginners:</b> Instead of starting the image from the random latent, StyleGAN starts every
/// image from the same learned block of features and lets the styles shape it layer by layer.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Input)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "2, 6", TestConstructorArgs = "4, 4, 4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "Only the batch size is read; the values are ignored. A rank-1 input is a batch of one.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class LearnedConstantInputLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank < 1) return null;
        // Forward reads the batch from the leading axis of a rank>=2 input; a rank-1 input is one sample.
        var batch = inputRank == 1 ? AxisRelation.Fixed(1) : AxisRelation.Same(TensorAxis.Batch);
        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, batch),
            new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(Channels)),
            new OutputAxisContract(TensorAxis.Height, AxisRelation.Fixed(Height)),
            new OutputAxisContract(TensorAxis.Width, AxisRelation.Fixed(Width)),
        };
    }

    /// <summary>Gets the number of channels of the constant.</summary>
    public int Channels { get; private set; }

    /// <summary>Gets the height of the constant.</summary>
    public int Height { get; private set; }

    /// <summary>Gets the width of the constant.</summary>
    public int Width { get; private set; }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _constant;

    /// <summary>
    /// Initializes a new instance of the <see cref="LearnedConstantInputLayer{T}"/> class.
    /// </summary>
    /// <param name="channels">Number of channels of the constant.</param>
    /// <param name="height">Height of the constant.</param>
    /// <param name="width">Width of the constant.</param>
    public LearnedConstantInputLayer(int channels, int height, int width)
        : base([-1], [channels, height, width], (IActivationFunction<T>)new IdentityActivation<T>())
    {
        if (channels <= 0)
            throw new ArgumentOutOfRangeException(nameof(channels), "Channels must be positive.");
        if (height <= 0)
            throw new ArgumentOutOfRangeException(nameof(height), "Height must be positive.");
        if (width <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), "Width must be positive.");

        Channels = channels;
        Height = height;
        Width = width;

        // Standard normal, as StyleGAN's torch.randn initialization of the constant.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        _constant = ArenaOwnership.Owned(Tensor<T>.FromVector(
            Engine.GenerateGaussianNoise<T>(channels * height * width, NumOps.Zero, NumOps.One, Random.Next()),
            [channels, height, width]));
        RegisterTrainableParameter(_constant, PersistentTensorRole.Weights);
    }

    /// <summary>
    /// The input's values are never read, only its batch size, so its domain is shape-only: no continuous input
    /// gradient exists to check, and every finite input of a shape gives the same output.
    /// </summary>
    public override LayerInputDomain GetInputDomain(int[]? inputShape) => ShapeOnlyTensorDomain.Value;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int batch = input.Rank >= 2 ? input.Shape[0] : 1;
        return Engine.TensorTile(Engine.Reshape(_constant, new[] { 1, Channels, Height, Width }), new[] { batch, 1, 1, 1 });
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }
}
