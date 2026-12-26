using AiDotNet.Diffusion.VAE;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video.Enhancement;

namespace AiDotNet.Video.Inpainting;

/// <summary>
/// The temporal patch discriminator (class <c>Discriminator</c>) that STTN (<c>model/sttn.py</c>), FuseFormer
/// (<c>model/fuseformer.py</c>), E2FGVI (<c>model/e2fgvi.py</c>), FlowLens (<c>model/flowlens.py</c>) and ProPainter
/// (<c>model/propainter.py</c>) share: six 3x5x5 convolutions over a clip, stride 2 in height and width, nf, 2 nf, then 4 nf
/// channels, the first five spectrally normalized, bias-free and followed by LeakyReLU(0.2). There is no sigmoid, as the
/// hinge loss reads the raw scores.
/// </summary>
internal sealed class TemporalPatchDiscriminator<T> : LazyWeightModule<T>
{
    private const int Depth = 6;
    private readonly LazyWeight<T>[] _weights = new LazyWeight<T>[Depth];
    private readonly LazyWeight<T> _lastBias;

    // spectral_norm's left singular vectors: kept with the weights, but never trained.
    private readonly LazyWeight<T>[] _u = new LazyWeight<T>[Depth - 1];

    public TemporalPatchDiscriminator(int channels, int width)
    {
        int previous = channels;
        for (int i = 0; i < Depth; i++)
        {
            int next = width * Math.Min(1 << i, 4);
            // BaseNetwork.init_weights: N(0, 0.02) weights, zero bias.
            _weights[i] = MgldOps.Weight<T>(new[] { next, previous, 3, 5, 5 }, previous * 75, MgldInit.Normal002);
            if (i < _u.Length) _u[i] = MgldOps.Weight<T>(new[] { next, 1 }, 1, MgldInit.Normal002);
            previous = next;
        }
        _lastBias = LazyWeight<T>.Constant(new[] { previous }, 0.0);
    }

    /// <summary>The tensors the discriminator's optimizer steps.</summary>
    public IReadOnlyList<Tensor<T>> Trained => _weights.Select(w => w.Value).Append(_lastBias.Value).ToList();

    /// <summary>Whether a training step has used the discriminator.</summary>
    public bool IsMaterialized => _weights[0].IsMaterialized;

    /// <summary>Scores of a clip of frames [T, C, H, W].</summary>
    public Tensor<T> Forward(Tensor<T> frames)
    {
        int t = frames.Shape[0], c = frames.Shape[1], h = frames.Shape[2], w = frames.Shape[3];
        var x = Engine.TensorPermute(Engine.Reshape(frames, new[] { 1, t, c, h, w }), new[] { 0, 2, 1, 3, 4 });
        for (int i = 0; i < _weights.Length; i++)
        {
            bool last = i == _weights.Length - 1;
            // The release pads the first convolution by 1 on every side and the others by (1, 2, 2).
            int pad = i == 0 ? 1 : 2;
            x = Engine.Conv3D(x, last ? _weights[i].Value : Normalized(i), new[] { 1, 2, 2 }, new[] { 1, pad, pad }, new[] { 1, 1, 1 });
            x = last ? MgldOps.ChannelBias(Engine, x, _lastBias.Value) : Engine.LeakyReLU(x, NumOps.FromDouble(0.2));
        }
        return x;
    }

    // torch.nn.utils.spectral_norm in training: one power iteration outside the tape, then W / (uᵀWv) on it.
    private Tensor<T> Normalized(int i)
    {
        var weight = _weights[i].Value;
        int rows = weight.Shape[0];
        var matrix = Engine.Reshape(weight, new[] { rows, weight.Length / rows });
        Tensor<T> u, v;
        using (new NoGradScope<T>())
        {
            var detached = Engine.StopGradient(matrix);
            v = Unit(Engine.TensorMatMul(Engine.TensorPermute(detached, new[] { 1, 0 }), _u[i].Value));
            u = Unit(Engine.TensorMatMul(detached, v));
            // Copied, not shared: the tape still reads this pass's u after the next pass has moved on.
            u.AsSpan().CopyTo(_u[i].Value.AsWritableSpan());
        }
        var sigma = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorMatMul(matrix, v), u), new[] { 0, 1 }, false);
        // As a matrix product: broadcasting 1 / sigma to the weights tiles it over millions of elements, and the gradient of
        // that tiling took most of a training step.
        var scale = Engine.Reshape(Engine.TensorReciprocal(sigma), new[] { 1, 1 });
        return Engine.Reshape(Engine.TensorMatMul(Engine.Reshape(weight, new[] { weight.Length, 1 }), scale), weight.Shape.ToArray());
    }

    private static Tensor<T> Unit(Tensor<T> x)
    {
        var norm = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(x), new[] { 0, 1 }, true));
        return Engine.TensorDivide(x, Engine.TensorBroadcastTo(Engine.TensorAddScalar(norm, NumOps.FromDouble(1e-12)), x.Shape.ToArray()));
    }

    protected override IEnumerable<LazyWeight<T>> OwnWeights() => _weights.Append(_lastBias).Concat(_u);
}

/// <summary>
/// The training step of the releases (<c>core/trainer.py</c>) of STTN (<c>configs/youtube-vos.json</c>), FuseFormer
/// (<c>configs/youtube-vos.json</c>), E2FGVI (<c>configs/train_e2fgvi.json</c>), FlowLens
/// (<c>configs/KITTI360EX-I_FlowLens.json</c>) and ProPainter (<c>configs/train_propainter.json</c>): L1 inside the hole and
/// L1 outside it, each divided by the area it covers, plus a hinge GAN loss on the frames with only the hole filled in.
/// </summary>
/// <remarks>
/// The discriminator only exists for training, so it is not part of the model's parameters. A model saves it as declared
/// state, which files written before it existed simply lack.
/// </remarks>
internal sealed class InpaintingAdversary<T>
{
    // "hole_weight": 1, "valid_weight": 1, "adversarial_weight": 0.01, "GAN_LOSS": "hinge" in all five configurations.
    internal const double HoleWeight = 1.0, ValidWeight = 1.0, AdversarialWeight = 0.01;

    private const string WhyEager = "the discriminator's spectral normalization moves on at every pass, which a compiled plan would freeze";
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly TemporalPatchDiscriminator<T> _discriminator;
    private Tensor<T>? _lastFake;

    private readonly double _learningRate;
    private readonly int[] _milestones;
    private readonly bool _discriminatorFirst;

    /// <param name="channels">The frames' channels.</param>
    /// <param name="width">The discriminator's <c>nf</c>.</param>
    /// <param name="learningRate">The learning rate of both networks.</param>
    /// <param name="milestones">The iterations after which that rate falls to a tenth.</param>
    /// <param name="discriminatorFirst">Whether the discriminator steps before the generator.</param>
    internal InpaintingAdversary(int channels, int width, double learningRate, int[] milestones, bool discriminatorFirst)
    {
        _discriminator = new TemporalPatchDiscriminator<T>(channels, width);
        _learningRate = learningRate;
        _milestones = milestones;
        _discriminatorFirst = discriminatorFirst;
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    internal IReadOnlyList<Tensor<T>> DiscriminatorParameters => _discriminator.Trained;

    /// <summary>The discriminator's state for saving; null until a training step has used it.</summary>
    internal Vector<T>? State
    {
        get => _discriminator.IsMaterialized ? _discriminator.GetParameters() : null;
        set
        {
            if (value is not null) _discriminator.SetParameters(value);
        }
    }

    /// <summary>This release's Adam, for the generator and the discriminator alike.</summary>
    internal AdamOptimizer<T, Tensor<T>, Tensor<T>> ReleaseAdam(IFullModel<T, Tensor<T>, Tensor<T>> model)
        => ReleaseAdam(model, _learningRate, _milestones);

    /// <summary>"beta1": 0 and "beta2": 0.99 in all five configurations; none of the trainers clips gradients.</summary>
    internal static AdamOptimizer<T, Tensor<T>, Tensor<T>> ReleaseAdam(
        IFullModel<T, Tensor<T>, Tensor<T>> model, double learningRate, int[] milestones)
        => new(model, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            Beta1 = 0.0,
            Beta2 = 0.99,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            UseAMSGrad = false,
            EnableGradientClipping = false,
            LearningRateScheduler = new MultiStepLRScheduler(learningRate, milestones, 0.1),
            // The releases count iterations, not epochs.
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });

    /// <summary>hole_loss + valid_loss of frames [N, C, H, W] under a mask [N, 1, H, W] with 1 in the hole.</summary>
    internal static Tensor<T> ReconstructionLoss(Tensor<T> prediction, Tensor<T> target, Tensor<T> mask)
    {
        var known = Engine.TensorSubtract(Engine.TensorOnesLike(mask), mask);
        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(AreaL1(prediction, target, mask), NumOps.FromDouble(HoleWeight)),
            Engine.TensorMultiplyScalar(AreaL1(prediction, target, known), NumOps.FromDouble(ValidWeight)));
    }

    // l1_loss(pred * area, frames * area) / mean(area). An empty area, which the releases never draw, counts as zero.
    private static Tensor<T> AreaL1(Tensor<T> prediction, Tensor<T> target, Tensor<T> area)
    {
        var difference = Engine.TensorAbs(Engine.TensorSubtract(prediction, target));
        var masked = Engine.TensorMultiply(difference, Engine.TensorBroadcastTo(area, difference.Shape.ToArray()));
        var covered = Engine.TensorClamp(Mean(area), NumOps.FromDouble(1e-8), NumOps.One);
        return Engine.TensorDivide(Mean(masked), covered);
    }

    private static Tensor<T> Mean(Tensor<T> x) => Engine.ReduceMean(x, Enumerable.Range(0, x.Rank).ToArray(), false);

    // comp_imgs = frames * (1 - masks) + masks * pred_imgs
    private static Tensor<T> Composite(Tensor<T> prediction, Tensor<T> target, Tensor<T> mask)
    {
        var hole = Engine.TensorBroadcastTo(mask, target.Shape.ToArray());
        var known = Engine.TensorSubtract(Engine.TensorOnesLike(hole), hole);
        return Engine.TensorAdd(Engine.TensorMultiply(target, known), Engine.TensorMultiply(prediction, hole));
    }

    // AdversarialLoss('hinge'), is_disc=True: mean(relu(1 - real)) and mean(relu(1 + fake)), halved in the trainer.
    internal static Tensor<T> DiscriminatorHinge(Tensor<T> real, Tensor<T> fake)
        => Engine.TensorMultiplyScalar(
            Engine.TensorAdd(
                Mean(Engine.ReLU(Engine.TensorAddScalar(Engine.TensorNegate(real), NumOps.One))),
                Mean(Engine.ReLU(Engine.TensorAddScalar(fake, NumOps.One)))),
            NumOps.FromDouble(0.5));

    /// <summary>The two optimizer steps of one iteration.</summary>
    /// <param name="input">The raw frames [N, C, H, W].</param>
    /// <param name="target">The complete frames on the network's scale, same shape.</param>
    /// <param name="mask">The iteration's holes [N, 1, H, W].</param>
    /// <param name="reconstruct">The generator: raw frames and mask in, frames on the network's scale out.</param>
    /// <param name="generatorParameters">The generator's tensors.</param>
    /// <param name="generatorOptimizer">The generator's optimizer.</param>
    /// <param name="discriminatorOptimizer">The discriminator's optimizer.</param>
    /// <param name="extraLoss">A further term of the generator from raw frames, target and mask, or null for none.</param>
    /// <param name="afterStep">Receives the generator's loss after each of the two steps, once it is known.</param>
    internal IReadOnlyList<TrainingObjective<T>> Objectives(
        Tensor<T> input, Tensor<T> target, Tensor<T> mask, Func<Tensor<T>, Tensor<T>, Tensor<T>> reconstruct,
        Func<IReadOnlyList<Tensor<T>>> generatorParameters,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> generatorOptimizer,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> discriminatorOptimizer,
        Func<Tensor<T>, Tensor<T>, Tensor<T>, Tensor<T>>? extraLoss, Action<T> afterStep)
    {
        // Weights outlive the step, so they must not come from its arena.
        using (TensorArena.Suspend()) _discriminator.MaterializeParameters();
        _lastFake = null;
        var generatorLoss = NumOps.Zero;
        bool generatorStepped = false;
        void Report()
        {
            if (generatorStepped) afterStep(generatorLoss);
        }

        var generator = new TrainingObjective<T>(new[] { input, target, mask }, data =>
        {
            var prediction = reconstruct(data[0], data[2]);
            var composite = Composite(prediction, data[1], data[2]);
            // Only a discriminator that steps afterwards reuses these frames.
            if (!_discriminatorFirst) _lastFake = Engine.StopGradient(composite);
            // AdversarialLoss('hinge'), is_disc=False: mean(-D(comp)).
            var adversarial = Engine.TensorNegate(Mean(_discriminator.Forward(composite)));
            var loss = Engine.TensorAdd(ReconstructionLoss(prediction, data[1], data[2]),
                Engine.TensorMultiplyScalar(adversarial, NumOps.FromDouble(AdversarialWeight)));
            return extraLoss is null ? loss : Engine.TensorAdd(loss, extraLoss(data[0], data[1], data[2]));
        })
        {
            Optimizer = generatorOptimizer,
            Parameters = generatorParameters,
            EagerReason = WhyEager,
            OnLoss = loss =>
            {
                generatorLoss = loss;
                generatorStepped = true;
                Report();
            },
        };
        var discriminator = new TrainingObjective<T>(
            () => new[] { target, _lastFake ?? Fake() },
            data => DiscriminatorHinge(_discriminator.Forward(data[0]), _discriminator.Forward(data[1])))
        {
            Optimizer = discriminatorOptimizer,
            Parameters = () => _discriminator.Trained,
            EagerReason = WhyEager,
            // The step that ran last is the discriminator's, but the model's loss is the generator's.
            OnLoss = _ => Report(),
            AfterStep = () => _lastFake = null,
        };
        return _discriminatorFirst ? new[] { discriminator, generator } : new[] { generator, discriminator };

        Tensor<T> Fake()
        {
            using var noGrad = new NoGradScope<T>();
            return Composite(reconstruct(input, mask), target, mask);
        }
    }
}
