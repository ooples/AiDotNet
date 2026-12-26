using AiDotNet.Diffusion.VAE;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Video.Enhancement;

/// <summary>
/// A clip discriminator: strided 3x3 image convolutions, each followed by a residual temporal convolution over three
/// frames, and one score per patch and frame.
/// </summary>
/// <remarks>
/// VideoGigaGAN has no official code, and the paper (Xu et al. 2024, Sec. 3.2) only says that GigaGAN's image discriminator
/// is inflated with temporal modules like the generator's, which start at zero so that training starts from an image model.
/// That zero start is kept here; the number and width of the layers are this library's choice.
/// </remarks>
internal sealed class InflatedPatchDiscriminator<T> : LazyWeightModule<T>
{
    private static readonly int[] Widths = { 64, 128, 256, 512 };
    private readonly MgldConv2d<T>[] _spatial = new MgldConv2d<T>[Widths.Length];
    private readonly MgldConv2d<T>[] _temporal = new MgldConv2d<T>[Widths.Length];
    private readonly MgldConv2d<T> _score = new(Widths[Widths.Length - 1], 1, 3, padding: 1);

    public InflatedPatchDiscriminator(int channels)
    {
        int previous = channels;
        for (int i = 0; i < Widths.Length; i++)
        {
            _spatial[i] = new MgldConv2d<T>(previous, Widths[i], 3, stride: 2, padding: 1);
            // On [N, C, T, H * W]: three frames, one pixel.
            _temporal[i] = new MgldConv2d<T>(Widths[i], Widths[i], 3, 1, 1, 0, init: MgldInit.Zero);
            previous = Widths[i];
        }
    }

    /// <summary>Whether a training step has used the discriminator.</summary>
    public bool IsMaterialized { get; private set; }

    /// <summary>Scores of clips [N, T, C, H, W].</summary>
    public Tensor<T> Forward(Tensor<T> clips)
    {
        int n = clips.Shape[0], t = clips.Shape[1];
        var x = Engine.Reshape(clips, new[] { n * t, clips.Shape[2], clips.Shape[3], clips.Shape[4] });
        for (int i = 0; i < Widths.Length; i++)
        {
            x = Engine.LeakyReLU(_spatial[i].Forward(x), NumOps.FromDouble(0.2));
            int c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
            var time = Engine.TensorPermute(Engine.Reshape(x, new[] { n, t, c, h * w }), new[] { 0, 2, 1, 3 });
            var change = Engine.TensorPermute(_temporal[i].Forward(time), new[] { 0, 2, 1, 3 });
            x = Engine.TensorAdd(x, Engine.Reshape(change, new[] { n * t, c, h, w }));
        }
        return _score.Forward(x);
    }

    /// <summary>Allocates the weights a training step needs.</summary>
    public void Prepare()
    {
        MaterializeParameters();
        IsMaterialized = true;
    }

    protected override IEnumerable<LazyWeightModule<T>?> Children() => _spatial.Concat(_temporal).Append(_score);
}

/// <summary>
/// LPIPS (Zhang et al. 2018, richzhang/PerceptualSimilarity) on VGG16. Only useful with the released weights.
/// </summary>
internal sealed class LpipsVgg16<T> : LazyWeightModule<T>
{
    private static readonly int[] Widths = { 64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512 };

    // The layers whose ReLU output is compared; the next one follows a 2x2 max pooling.
    private static readonly int[] StageEnds = { 1, 3, 6, 9, 12 };
    private static readonly double[] Shift = { -0.030, -0.088, -0.188 };
    private static readonly double[] Scale = { 0.458, 0.448, 0.450 };
    private readonly MgldConv2d<T>[] _convs;
    private readonly LazyWeight<T>[] _lin;

    public LpipsVgg16()
    {
        _convs = Widths.Select((width, i) => new MgldConv2d<T>(i == 0 ? 3 : Widths[i - 1], width, 3, padding: 1)).ToArray();
        _lin = StageEnds.Select(end => LazyWeight<T>.Constant(new[] { Widths[end] }, 1.0)).ToArray();
    }

    // The convolutions' places in torchvision's vgg16.features.
    private static readonly int[] TorchvisionIndex = { 0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28 };

    /// <summary>Copies torchvision's VGG16 and LPIPS's linear weights in.</summary>
    public void Load(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        for (int i = 0; i < _convs.Length; i++)
        {
            var tensors = _convs[i].GetParameterStateChunks().Select(chunk => chunk.Tensor).ToArray();
            string name = "features." + TorchvisionIndex[i];
            source.CopyTo(name + ".weight", tensors[0].Shape.ToArray(), tensors[0]);
            source.CopyTo(name + ".bias", tensors[1].Shape.ToArray(), tensors[1]);
        }
        for (int k = 0; k < _lin.Length; k++)
            source.CopyTo($"lin{k}.model.1.weight", new[] { 1, _lin[k].Shape[0], 1, 1 }, _lin[k].Value);
    }

    private List<Tensor<T>> Features(Tensor<T> images)
    {
        var channels = Enumerable.Range(0, 3).Select(c => Engine.TensorMultiplyScalar(
            Engine.TensorAddScalar(Engine.TensorNarrow(images, 1, c, 1), NumOps.FromDouble(-Shift[c])),
            NumOps.FromDouble(1.0 / Scale[c]))).ToArray();
        var x = Engine.TensorConcatenate(channels, 1);
        var features = new List<Tensor<T>>();
        for (int i = 0; i < _convs.Length; i++)
        {
            if (features.Count > 0 && i == StageEnds[features.Count - 1] + 1) x = Engine.MaxPool2D(x, 2, 2);
            x = Engine.ReLU(_convs[i].Forward(x));
            if (i == StageEnds[features.Count]) features.Add(x);
        }
        return features;
    }

    private static Tensor<T> Unit(Tensor<T> x)
    {
        // normalize_tensor adds 1e-10 to the norm; the one inside the root keeps its gradient finite where every channel is 0.
        var norm = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.ReduceSum(Engine.TensorSquare(x), new[] { 1 }, keepDims: true), NumOps.FromDouble(1e-20)));
        return Engine.TensorDivide(x, Engine.TensorBroadcastTo(Engine.TensorAddScalar(norm, NumOps.FromDouble(1e-10)), x.Shape.ToArray()));
    }

    /// <summary>The distance averaged over images [N, 3, H, W] in [-1, 1]; H and W of at least 16.</summary>
    public Tensor<T> Loss(Tensor<T> output, Tensor<T> target)
    {
        var targets = Features(target);
        var outputs = Features(output);
        Tensor<T>? total = null;
        for (int k = 0; k < outputs.Count; k++)
        {
            var difference = Engine.TensorSquare(Engine.TensorSubtract(Unit(outputs[k]), Unit(targets[k])));
            var lin = Engine.TensorBroadcastTo(Engine.Reshape(_lin[k].Value, new[] { 1, difference.Shape[1], 1, 1 }), difference.Shape.ToArray());
            var term = Engine.ReduceMean(Engine.ReduceSum(Engine.TensorMultiply(difference, lin), new[] { 1 }, keepDims: false), new[] { 0, 1, 2 }, false);
            total = total is null ? term : Engine.TensorAdd(total, term);
        }
        return total ?? throw new InvalidOperationException("LPIPS has no stages.");
    }

    protected override IEnumerable<LazyWeight<T>> OwnWeights() => _lin;

    protected override IEnumerable<LazyWeightModule<T>?> Children() => _convs;
}

/// <summary>A loaded LPIPS network, held apart from a model's parameters: it judges the training and never predicts.</summary>
internal sealed class LpipsHolder<T>
{
    internal LpipsHolder(LpipsVgg16<T> network) => Network = network;

    internal LpipsVgg16<T> Network { get; }
}

/// <summary>
/// VideoGigaGAN's losses (Xu et al. 2024, Eq. 2 and Sec. 4.1): a non-saturating GAN loss weighted 0.05, R1
/// regularization weighted 0.2048, LPIPS weighted 5 and a Charbonnier loss weighted 10.
/// </summary>
/// <remarks>There is no official code: every value the paper leaves out is named as this library's choice where it is set.</remarks>
internal sealed class VideoGigaGanLosses<T>
{
    // Sec. 4.1. The GAN and LPIPS weights are options with the paper's values as defaults.
    internal const double R1Weight = 0.2048, CharbonnierWeight = 10.0;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    // The paper gives no smoothing constant. sqrt(d^2 + 1e-12) is that of BasicVSR++, whose propagation it builds on.
    private readonly CharbonnierLoss<T> _charbonnier = new(1e-6);
    private readonly InflatedPatchDiscriminator<T> _discriminator;

    internal VideoGigaGanLosses(int channels) => _discriminator = new InflatedPatchDiscriminator<T>(channels);

    private static IEngine Engine => AiDotNetEngine.Current;

    internal IReadOnlyList<Tensor<T>> DiscriminatorParameters
        => _discriminator.GetParameterStateChunks().Select(chunk => chunk.Tensor).ToList();

    /// <summary>The discriminator's weights for saving; null until a training step has used it.</summary>
    internal Vector<T>? State
    {
        get => _discriminator.IsMaterialized ? _discriminator.GetParameters() : null;
        set
        {
            if (value is null) return;
            _discriminator.Prepare();
            _discriminator.SetParameters(value);
        }
    }

    internal void Prepare()
    {
        // Weights outlive the step, so they must not come from its arena.
        using (TensorArena.Suspend()) _discriminator.Prepare();
    }

    private static Tensor<T> Mean(Tensor<T> x) => Engine.ReduceMean(x, Enumerable.Range(0, x.Rank).ToArray(), false);

    private static Tensor<T> Weighted(Tensor<T> loss, double weight) => Engine.TensorMultiplyScalar(loss, NumOps.FromDouble(weight));

    // [T, C, H, W] is one clip, [N, T, C, H, W] are N, and [C, H, W] is a clip of one frame.
    private static Tensor<T> AsClips(Tensor<T> frames)
    {
        int rank = frames.Rank, c = frames.Shape[rank - 3], h = frames.Shape[rank - 2], w = frames.Shape[rank - 1];
        int n = rank == 5 ? frames.Shape[0] : 1;
        return Engine.Reshape(frames, new[] { n, frames.Length / (n * c * h * w), c, h, w });
    }

    // LPIPS reads [-1, 1]; the network's frames are in [0, 1].
    private static Tensor<T> LpipsImages(Tensor<T> frames)
    {
        int rank = frames.Rank, h = frames.Shape[rank - 2], w = frames.Shape[rank - 1];
        var images = Engine.Reshape(frames, new[] { frames.Length / (3 * h * w), 3, h, w });
        return Engine.TensorSubtractScalar(Weighted(images, 2.0), NumOps.One);
    }

    /// <summary>10 Charbonnier + 5 LPIPS, averaged over the frames.</summary>
    internal Tensor<T> Reconstruction(Tensor<T> output, Tensor<T> target, LpipsVgg16<T>? lpips, double perceptualWeight)
    {
        var loss = Weighted(_charbonnier.ComputeTapeLoss(output, target), CharbonnierWeight);
        return lpips is null
            ? loss
            : Engine.TensorAdd(loss, Weighted(lpips.Loss(LpipsImages(output), LpipsImages(target)), perceptualWeight));
    }

    /// <summary>The generator's non-saturating loss: softplus(-D(fake)).</summary>
    internal Tensor<T> Adversarial(Tensor<T> output) => Mean(Engine.Softplus(Engine.TensorNegate(_discriminator.Forward(AsClips(output)))));

    /// <summary>softplus(D(fake)) + softplus(-D(real)) + 0.2048 R1.</summary>
    internal Tensor<T> Discriminator(Tensor<T> real, Tensor<T> fake)
    {
        var loss = Engine.TensorAdd(
            Mean(Engine.Softplus(_discriminator.Forward(AsClips(fake)))),
            Mean(Engine.Softplus(Engine.TensorNegate(_discriminator.Forward(AsClips(real))))));
        // A shape probe records nothing, so there is nothing to differentiate.
        return GradientRecording.IsRecording<T>() ? Engine.TensorAdd(loss, Weighted(R1(AsClips(real)), R1Weight)) : loss;
    }

    // Mescheder et al. 2018: the squared norm of D's gradient at the real clips, averaged over them. The paper doesn't say
    // whether its weight includes that work's factor 1/2; it is applied as written, without it.
    private Tensor<T> R1(Tensor<T> real)
    {
        // The input gradients outlive the inner tape, and an arena may reissue a step's tensors at a tape boundary.
        using var noArena = TensorArena.Suspend();
        var input = new Tensor<T>(real.Shape.ToArray());
        real.AsSpan().CopyTo(input.AsWritableSpan());
        Tensor<T> gradient;
        using (var tape = new GradientTape<T>())
        {
            var scores = _discriminator.Forward(input);
            var sum = Engine.ReduceSum(scores, Enumerable.Range(0, scores.Rank).ToArray(), keepDims: false);
            if (!tape.ComputeGradients(sum, new[] { input }, createGraph: true).TryGetValue(input, out var found))
                throw new InvalidOperationException("The discriminator does not depend on its input.");
            gradient = found;
        }
        var squared = Engine.ReduceSum(Engine.TensorSquare(gradient), Enumerable.Range(0, gradient.Rank).ToArray(), keepDims: false);
        return Weighted(squared, 1.0 / real.Shape[0]);
    }
}
