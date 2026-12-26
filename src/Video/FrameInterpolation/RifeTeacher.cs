using AiDotNet.Diffusion.VAE;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;

namespace AiDotNet.Video.FrameInterpolation;

/// <summary>
/// RIFE's privileged teacher (<c>block_tea = IFBlock(16+4, c=90)</c> of hzwer/ECCV2022-RIFE, <c>model/IFNet.py</c>): it sees
/// the frame to predict and refines the student's flows and fusion mask. It exists only for training.
/// </summary>
internal sealed class RifeTeacherBlock<T> : LazyWeightModule<T>
{
    private const int Width = 90;
    private readonly AbmeConv2d<T>[] _convs = new AbmeConv2d<T>[10];
    private readonly LazyWeight<T>[] _slopes = new LazyWeight<T>[10];
    private readonly LazyWeight<T> _lastWeight, _lastBias;

    public RifeTeacherBlock(int channels)
    {
        // conv0: two stride-2 convolutions; convblock: eight more. Every one is followed by a PReLU per channel.
        for (int i = 0; i < _convs.Length; i++)
        {
            // Both frames, both warped frames and the ground truth, the mask, and four flow channels.
            int inputs = i == 0 ? 5 * channels + 1 + 4 : i == 1 ? Width / 2 : Width;
            int outputs = i == 0 ? Width / 2 : Width;
            _convs[i] = new AbmeConv2d<T>(inputs, outputs, 3, i < 2 ? 2 : 1, 1, 1, AbmeInit.TorchDefault, leaky: false);
            _slopes[i] = LazyWeight<T>.Constant(new[] { outputs }, 0.25);
        }
        // lastconv = nn.ConvTranspose2d(c, 5, 4, 2, 1); torch takes its fan-in from the output channels.
        _lastWeight = LazyWeight<T>.Uniform(new[] { Width, 5, 4, 4 }, 5 * 16);
        _lastBias = LazyWeight<T>.Uniform(new[] { 5 }, 5 * 16);
    }

    /// <summary>Whether a training step has used the teacher.</summary>
    public bool IsMaterialized => _lastWeight.IsMaterialized;

    /// <summary>The tensors the optimizer steps together with the student's.</summary>
    public IReadOnlyList<Tensor<T>> Trained => GetParameterStateChunks().Select(chunk => chunk.Tensor).ToList();

    /// <summary>The corrections of the student's flows [N, 4, H, W] and mask logits [N, 1, H, W] (IFBlock.forward at scale 1).</summary>
    public (Tensor<T> Flow, Tensor<T> Mask) Forward(Tensor<T> images, Tensor<T> flow)
    {
        int height = flow.Shape[2], width = flow.Shape[3];
        var x = Run(1, Run(0, Engine.TensorConcatenate(new[] { images, flow }, 1)));
        var skip = x;
        for (int i = 2; i < _convs.Length; i++) x = Run(i, x);
        x = Engine.TensorAdd(x, skip);
        x = MgldOps.ChannelBias(Engine,
            Engine.ConvTranspose2D(x, _lastWeight.Value, new[] { 2, 2 }, new[] { 1, 1 }, new[] { 0, 0 }), _lastBias.Value);
        x = Engine.Interpolate(x, new[] { 2 * x.Shape[2], 2 * x.Shape[3] }, InterpolateMode.Bilinear, false);
        // The release only trains on sizes divisible by 32; at others the two strides round up, so the excess is cut off.
        x = Engine.TensorNarrow(Engine.TensorNarrow(x, 2, 0, height), 3, 0, width);
        return (Engine.TensorMultiplyScalar(Engine.TensorNarrow(x, 1, 0, 4), NumOps.FromDouble(2.0)), Engine.TensorNarrow(x, 1, 4, 1));
    }

    private Tensor<T> Run(int i, Tensor<T> x)
    {
        var y = _convs[i].Forward(x);
        var slope = Engine.TensorBroadcastTo(Engine.Reshape(_slopes[i].Value, new[] { 1, y.Shape[1], 1, 1 }), y.Shape.ToArray());
        return Engine.TensorSubtract(Engine.ReLU(y), Engine.TensorMultiply(slope, Engine.ReLU(Engine.TensorNegate(y))));
    }

    protected override IEnumerable<LazyWeight<T>> OwnWeights() => _slopes.Append(_lastWeight).Append(_lastBias);

    protected override IEnumerable<LazyWeightModule<T>?> Children() => _convs;
}

/// <summary>
/// A model's teacher, held apart from its parameters: it is no part of the network that predicts, so it doesn't count as
/// one, and files written before it existed still load.
/// </summary>
internal sealed class RifeTeacher<T>
{
    private readonly RifeTeacherBlock<T> _block;

    internal RifeTeacher(int channels) => _block = new RifeTeacherBlock<T>(channels);

    internal IReadOnlyList<Tensor<T>> Trained => _block.Trained;

    /// <summary>The weights for saving; null until a training step has used them.</summary>
    internal Vector<T>? State
    {
        get => _block.IsMaterialized ? _block.GetParameters() : null;
        set
        {
            if (value is not null) _block.SetParameters(value);
        }
    }

    internal void Prepare()
    {
        // Weights outlive the step, so they must not come from its arena.
        using (TensorArena.Suspend()) _block.MaterializeParameters();
    }

    internal (Tensor<T> Flow, Tensor<T> Mask) Forward(Tensor<T> images, Tensor<T> flow) => _block.Forward(images, flow);
}

/// <summary>RIFE's loss terms (<c>model/RIFE.py</c>, <c>model/laplacian.py</c> and <c>model/IFNet.py</c> of hzwer/ECCV2022-RIFE).</summary>
internal static class RifeLosses
{
    // LapLoss(max_levels=5).
    private const int LaplacianLevels = 5;

    // "loss_G = loss_l1 + loss_tea + loss_distill * 0.01", for the midpoint model.
    internal const double DistillationWeight = 0.01;

    // The teacher has to be this much closer to the truth before the student follows it.
    private const double TeacherMargin = 0.01;

    /// <summary>LapLoss: the L1 distances of the five levels of both Laplacian pyramids, summed.</summary>
    internal static Tensor<T> Laplacian<T>(IEngine engine, Tensor<T> prediction, Tensor<T> target)
    {
        int h = target.Shape[2], w = target.Shape[3];
        // Five halvings with a reflected border of 2 need multiples of 32 of at least 64. The release crops to 224; other
        // sizes are padded with zeros, as inference_img.py pads, in both images alike, and the mean is taken over the
        // original area.
        int paddedH = Math.Max(64, (h + 31) / 32 * 32), paddedW = Math.Max(64, (w + 31) / 32 * 32);
        if (paddedH == h && paddedW == w) return EmaOps.LaplacianLoss(engine, prediction, target, LaplacianLevels);
        var ops = MathHelper.GetNumericOperations<T>();
        var padding = new[] { 0, paddedW - w, 0, paddedH - h };
        var loss = EmaOps.LaplacianLoss(engine, engine.PadNd(prediction, padding, PadMode.Constant, ops.Zero),
            engine.PadNd(target, padding, PadMode.Constant, ops.Zero), LaplacianLevels);
        return engine.TensorMultiplyScalar(loss, ops.FromDouble((double)paddedH * paddedW / ((double)h * w)));
    }

    /// <summary>
    /// loss_distill: the root mean square difference of the student's flows from the teacher's, where the teacher's frame
    /// is closer to the truth by more than 0.01.
    /// </summary>
    internal static Tensor<T> Distillation<T>(IEngine engine, Tensor<T> studentFlow, Tensor<T> teacherFlow,
        Tensor<T> studentFrame, Tensor<T> teacherFrame, Tensor<T> target)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        Tensor<T> Error(Tensor<T> frame) => engine.ReduceMean(engine.TensorAbs(engine.TensorSubtract(engine.StopGradient(frame), target)), new[] { 1 }, true);
        var follows = engine.StopGradient(engine.TensorGreaterThan(
            engine.TensorSubtract(Error(studentFrame), Error(teacherFrame)), ops.FromDouble(TeacherMargin)));
        var squared = engine.ReduceMean(engine.TensorSquare(engine.TensorSubtract(engine.StopGradient(teacherFlow), studentFlow)), new[] { 1 }, true);
        // The release takes the bare root, whose gradient is infinite where both flows are equal.
        var distance = engine.TensorSqrt(engine.TensorAddScalar(squared, ops.FromDouble(1e-12)));
        return engine.ReduceMean(engine.TensorMultiply(distance, follows), new[] { 0, 1, 2, 3 }, false);
    }
}
