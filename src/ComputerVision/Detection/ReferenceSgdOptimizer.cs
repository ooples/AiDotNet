using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Optimizers.Fused;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Detection;

/// <summary>
/// <c>torch.optim.SGD</c> as the published detectors are trained with it: the weight decay is added to the gradient, the
/// velocity accumulates that gradient without the learning rate, and Nesterov's variant looks one step ahead.
/// </summary>
/// <remarks>
/// Weight decay applies to every parameter, or only to weight matrices and convolution kernels, which leaves out biases and
/// normalization parameters as ultralytics' <c>build_optimizer</c> does.
/// </remarks>
internal sealed class ReferenceSgdOptimizer<T> : MomentumOptimizer<T, Tensor<T>, Tensor<T>>, IFusedOptimizerSpec
{
    private readonly bool _nesterov;
    private readonly double _weightDecay;
    private readonly bool _decayKernelsOnly;
    private readonly Dictionary<Tensor<T>, Tensor<T>> _velocity = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>Creates the optimizer.</summary>
    /// <param name="model">The model it trains.</param>
    /// <param name="learningRate">The learning rate.</param>
    /// <param name="momentum">The momentum.</param>
    /// <param name="weightDecay">The L2 coefficient added to the gradient.</param>
    /// <param name="nesterov">Whether to use Nesterov momentum.</param>
    /// <param name="decayKernelsOnly">Whether biases and normalization parameters take no weight decay.</param>
    /// <param name="maxGradientNorm">The bound of the global gradient norm, or null for none.</param>
    internal ReferenceSgdOptimizer(IFullModel<T, Tensor<T>, Tensor<T>> model, double learningRate, double momentum, double weightDecay,
        bool nesterov = false, bool decayKernelsOnly = false, double? maxGradientNorm = null)
        : base(model, new MomentumOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            InitialMomentum = momentum,
            UseAdaptiveMomentum = false,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = maxGradientNorm.HasValue,
            MaxGradientNorm = maxGradientNorm ?? 1.0,
        })
    {
        _nesterov = nesterov;
        _weightDecay = weightDecay;
        _decayKernelsOnly = decayKernelsOnly;
    }

    // The compiled momentum kernel has neither the decay groups nor Nesterov's step.
    bool IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out FusedOptimizerConfig config)
    {
        config = default;
        return false;
    }

    /// <inheritdoc/>
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);
        foreach (var parameter in context.Parameters)
        {
            if (!context.Gradients.TryGetValue(parameter, out var gradient)) continue;
            if (_weightDecay != 0 && (!_decayKernelsOnly || parameter.Rank > 1))
                gradient = Engine.TensorAdd(gradient, Engine.TensorMultiplyScalar(parameter, NumOps.FromDouble(_weightDecay)));

            // The first step's velocity is the gradient itself.
            var velocity = _velocity.TryGetValue(parameter, out var previous)
                ? Engine.TensorAdd(Engine.TensorMultiplyScalar(previous, CurrentMomentum), gradient)
                : Engine.TensorMultiplyScalar(gradient, NumOps.One);
            _velocity[parameter] = velocity;

            var step = _nesterov ? Engine.TensorAdd(gradient, Engine.TensorMultiplyScalar(velocity, CurrentMomentum)) : velocity;
            Engine.TensorSubtractInPlace(parameter, Engine.TensorMultiplyScalar(step, CurrentLearningRate));
        }
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _velocity.Clear();
    }
}
