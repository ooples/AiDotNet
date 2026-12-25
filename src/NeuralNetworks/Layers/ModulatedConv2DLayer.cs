using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// StyleGAN2's style-modulated 2D convolution with weight demodulation and per-channel noise injection.
/// </summary>
/// <remarks>
/// <para>
/// Each sample's intermediate latent <c>w</c> is mapped by a learned affine transform to per-input-channel
/// styles <c>s = A w + b</c> (the affine bias starts at 1). The convolution weights are modulated by the styles
/// and, when <see cref="Demodulate"/> is set, demodulated per output channel (Karras et al. 2020, eq. 1 and 3):
/// <c>w'_oik = s_i w_oik</c>, <c>w''_oik = w'_oik / sqrt(sum_ik w'_oik^2 + 1e-8)</c>. This is computed as
/// StyleGAN2's non-fused form <c>conv(x * s, w) * d</c>, which is mathematically identical. Per-pixel Gaussian
/// noise scaled by a learned per-channel factor is then added (Karras et al. 2019, sec. 2), followed by the
/// bias and the activation.
/// </para>
/// <para><b>For Beginners:</b> The style vector decides how strongly each input feature map is used, so one
/// set of convolution weights can draw many different images. The noise adds fine random detail
/// (hair strands, skin pores) whose strength the network learns per channel.</para>
/// <para>
/// Call <see cref="SetStyle"/> (shape [batch, StyleDimension]) before <c>Forward</c>; without a style the
/// layer uses <c>w = 0</c>, so the styles equal the affine bias. <see cref="SetNoise"/> supplies the noise
/// image ([batch, 1, height, width]); without one, fresh noise is drawn on every forward.
/// </para>
/// <para>Reference: Karras et al., "Analyzing and Improving the Image Quality of StyleGAN", CVPR 2020.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, Cost = ComputeCost.High, TestInputShape = "2, 3, 5, 5", TestConstructorArgs = "3, 4, 3, 6")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "Feature maps to modulate; the style arrives through SetStyle.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class ModulatedConv2DLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        int scale = Upsample ? 2 : 1;
        if (inputRank == 3)
        {
            // Unbatched [Channels, Height, Width] input yields [OutputChannels, Height', Width'].
            return new[]
            {
                new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(OutputChannels)),
                new OutputAxisContract(TensorAxis.Height, AxisRelation.Scaled(TensorAxis.Height, scale)),
                new OutputAxisContract(TensorAxis.Width, AxisRelation.Scaled(TensorAxis.Width, scale)),
            };
        }
        if (inputRank != 4) return null;
        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(OutputChannels)),
            new OutputAxisContract(TensorAxis.Height, AxisRelation.Scaled(TensorAxis.Height, scale)),
            new OutputAxisContract(TensorAxis.Width, AxisRelation.Scaled(TensorAxis.Width, scale)),
        };
    }

    /// <summary>Gets the number of input feature maps.</summary>
    public int InputChannels { get; private set; }

    /// <summary>Gets the number of output feature maps.</summary>
    public int OutputChannels { get; private set; }

    /// <summary>Gets the (odd) square kernel size; the convolution keeps the spatial size.</summary>
    public int KernelSize { get; private set; }

    /// <summary>Gets the width of the intermediate latent <c>w</c> that drives the styles.</summary>
    public int StyleDimension { get; private set; }

    /// <summary>Gets whether the modulated weights are demodulated (false for StyleGAN2's toRGB layers).</summary>
    public bool Demodulate { get; private set; }

    /// <summary>Gets whether the input is upsampled 2x (nearest neighbor) before the convolution.</summary>
    public bool Upsample { get; private set; }

    /// <summary>Gets whether per-channel scaled noise is added to the output.</summary>
    public bool UseNoise { get; private set; }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _affineWeight;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _affineBias;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weight;

    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _noiseStrength;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    [Scratch]
    private Tensor<T>? _style;

    [Scratch]
    private Tensor<T>? _noise;

    /// <summary>
    /// Initializes a new instance of the <see cref="ModulatedConv2DLayer{T}"/> class.
    /// </summary>
    /// <param name="inputChannels">Number of input feature maps.</param>
    /// <param name="outputChannels">Number of output feature maps.</param>
    /// <param name="kernelSize">Odd square kernel size (3 for StyleGAN2's convolutions, 1 for toRGB).</param>
    /// <param name="styleDimension">Width of the intermediate latent <c>w</c>.</param>
    /// <param name="demodulate">Whether to demodulate the modulated weights. Default true.</param>
    /// <param name="upsample">Whether to upsample the input 2x before the convolution. Default false.</param>
    /// <param name="useNoise">Whether to add per-channel scaled noise. Default true.</param>
    /// <param name="activationFunction">Activation after the bias. Defaults to leaky ReLU (slope 0.2).</param>
    public ModulatedConv2DLayer(
        int inputChannels,
        int outputChannels,
        int kernelSize,
        int styleDimension,
        bool demodulate = true,
        bool upsample = false,
        bool useNoise = true,
        IActivationFunction<T>? activationFunction = null)
        : base([inputChannels], [outputChannels], activationFunction ?? new LeakyReLUActivation<T>(0.2))
    {
        if (inputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(inputChannels), "Input channels must be positive.");
        if (outputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputChannels), "Output channels must be positive.");
        if (kernelSize <= 0 || kernelSize % 2 == 0)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), "Kernel size must be a positive odd number.");
        if (styleDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(styleDimension), "Style dimension must be positive.");

        InputChannels = inputChannels;
        OutputChannels = outputChannels;
        KernelSize = kernelSize;
        StyleDimension = styleDimension;
        Demodulate = demodulate;
        Upsample = upsample;
        UseNoise = useNoise;

        _affineWeight = new Tensor<T>([inputChannels, styleDimension]);
        _affineBias = new Tensor<T>([inputChannels]);
        _weight = new Tensor<T>([outputChannels, inputChannels, kernelSize, kernelSize]);
        _noiseStrength = new Tensor<T>([outputChannels]);
        _bias = new Tensor<T>([outputChannels]);
        InitializeWeights();
    }

    private void InitializeWeights()
    {
        // Weights outlive any caller's TensorArena, which would reissue an engine result's buffer after Reset/Dispose.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();

        // Uniform with variance 1 / fan_in, the scale StyleGAN2's equalized learning rate applies at runtime.
        T affineScale = NumOps.FromDouble(Math.Sqrt(3.0 / StyleDimension));
        _affineWeight = ArenaOwnership.Owned(Engine.TensorRandomUniformRange<T>(
            _affineWeight._shape, NumOps.Negate(affineScale), affineScale, Random.Next()));
        T weightScale = NumOps.FromDouble(Math.Sqrt(3.0 / (InputChannels * KernelSize * KernelSize)));
        _weight = ArenaOwnership.Owned(Engine.TensorRandomUniformRange<T>(
            _weight._shape, NumOps.Negate(weightScale), weightScale, Random.Next()));

        // The affine bias starts at 1 (StyleGAN2 bias_init = 1), so an untrained layer is an unmodulated conv.
        _affineBias = new Tensor<T>(_affineBias._shape);
        Engine.TensorFill(_affineBias, NumOps.One);
        _noiseStrength = new Tensor<T>(_noiseStrength._shape);
        Engine.TensorFill(_noiseStrength, NumOps.Zero);
        _bias = new Tensor<T>(_bias._shape);
        Engine.TensorFill(_bias, NumOps.Zero);

        RegisterTrainableParameter(_affineWeight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_affineBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_weight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_noiseStrength, PersistentTensorRole.ScaleParameters);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    /// <summary>
    /// Sets the intermediate latent that modulates the next forward passes.
    /// </summary>
    /// <param name="style">The latent <c>w</c>, [batch, StyleDimension] (or [StyleDimension] for one sample).
    /// Pass <c>null</c> to fall back to <c>w = 0</c>.</param>
    /// <remarks>The tensor is used as given, so a style computed on the gradient tape trains the network that
    /// produced it (the mapping network).</remarks>
    public void SetStyle(Tensor<T>? style)
    {
        if (style is not null && style.Shape[style.Rank - 1] != StyleDimension)
        {
            throw new ArgumentException(
                $"Style must have {StyleDimension} features in its last axis, got [{string.Join(", ", style._shape)}].",
                nameof(style));
        }

        _style = style;
    }

    /// <summary>
    /// Sets the noise image added (after per-channel scaling) to the next forward passes.
    /// </summary>
    /// <param name="noise">Noise of shape [batch, 1, height, width] at this layer's output resolution, or
    /// <c>null</c> to draw fresh Gaussian noise on every forward.</param>
    public void SetNoise(Tensor<T>? noise)
    {
        _noise = noise;
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        bool unbatched = input.Rank == 3;
        if ((input.Rank != 4 && !unbatched) || input.Shape[input.Rank - 3] != InputChannels)
        {
            throw new ArgumentException(
                $"ModulatedConv2DLayer expects [batch, {InputChannels}, height, width], got [{string.Join(", ", input._shape)}].",
                nameof(input));
        }

        var x = unbatched
            ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] })
            : input;
        int batch = x.Shape[0];
        if (Upsample)
        {
            x = Engine.Upsample(x, 2, 2);
        }

        int height = x.Shape[2];
        int width = x.Shape[3];

        // Styles s = A w + b, one per input channel and sample: [B, I].
        var style = _style ?? new Tensor<T>([batch, StyleDimension]);
        if (style.Rank == 1)
        {
            style = Engine.Reshape(style, new[] { 1, StyleDimension });
        }

        if (style.Shape[0] != batch)
        {
            throw new ArgumentException(
                $"The style has {style.Shape[0]} samples but the input has {batch}.", nameof(input));
        }

        var styles = Engine.TensorAdd(
            Engine.TensorMatMul(style, Engine.TensorTranspose(_affineWeight)),
            Engine.Reshape(_affineBias, new[] { 1, InputChannels }));

        // Modulate: conv(x * s, w) equals the convolution with the per-sample weights s_i w_oik.
        var modulated = Engine.TensorMultiply(x,
            Engine.TensorTile(Engine.Reshape(styles, new[] { batch, InputChannels, 1, 1 }), new[] { 1, 1, height, width }));
        var output = Engine.Conv2D(modulated, _weight, 1, KernelSize / 2, 1);

        if (Demodulate)
        {
            // d_o = rsqrt(sum_ik (s_i w_oik)^2 + 1e-8) = rsqrt(sum_i s_i^2 * sum_k w_oik^2 + 1e-8): [B, O].
            var weightEnergy = Engine.ReduceSum(Engine.TensorMultiply(_weight, _weight), new[] { 2, 3 }, keepDims: false); // [O, I]
            var energy = Engine.TensorMatMul(Engine.TensorMultiply(styles, styles), Engine.TensorTranspose(weightEnergy)); // [B, O]
            var demodulation = Engine.TensorRsqrt(Engine.TensorAddScalar(energy, NumOps.FromDouble(1e-8)));
            output = Engine.TensorMultiply(output,
                Engine.TensorTile(Engine.Reshape(demodulation, new[] { batch, OutputChannels, 1, 1 }), new[] { 1, 1, height, width }));
        }

        if (UseNoise)
        {
            // Per-pixel noise drawn through CompiledStepRandom: a compiled training step draws new noise on every replay
            // instead of adding the first step's noise to every batch.
            var noise = _noise ?? AiDotNet.Training.CompiledStepRandom<T>.Draw([batch, 1, height, width], drawn =>
                Tensor<T>.FromVector(Engine.GenerateGaussianNoise<T>(drawn.Length, NumOps.Zero, NumOps.One, Random.Next()),
                    drawn._shape).AsSpan().CopyTo(drawn.AsWritableSpan()));
            var scaledNoise = Engine.TensorMultiply(
                Engine.TensorTile(noise, new[] { 1, OutputChannels, 1, 1 }),
                Engine.TensorTile(Engine.Reshape(_noiseStrength, new[] { 1, OutputChannels, 1, 1 }), new[] { batch, 1, height, width }));
            output = Engine.TensorAdd(output, scaledNoise);
        }

        output = Engine.TensorAdd(output,
            Engine.TensorTile(Engine.Reshape(_bias, new[] { 1, OutputChannels, 1, 1 }), new[] { batch, 1, height, width }));
        output = ApplyActivation(output);

        return unbatched
            ? Engine.Reshape(output, new[] { OutputChannels, height, width })
            : output;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _style = null;
        _noise = null;
    }
}
