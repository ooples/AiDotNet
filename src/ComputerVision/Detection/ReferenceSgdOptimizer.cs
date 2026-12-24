using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Optimizers.Fused;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Detection;

/// <summary>
/// <c>torch.optim.SGD</c> as the published detectors are trained with it: the weight decay is added to the gradient, the
/// velocity accumulates that gradient without the learning rate.
/// </summary>
internal sealed class ReferenceSgdOptimizer<T> : MomentumOptimizer<T, Tensor<T>, Tensor<T>>, IFusedOptimizerSpec
{
    private readonly double _weightDecay;
    private readonly Dictionary<Tensor<T>, Tensor<T>> _velocity = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>Creates the optimizer.</summary>
    /// <param name="model">The model it trains.</param>
    /// <param name="learningRate">The learning rate.</param>
    /// <param name="momentum">The momentum.</param>
    /// <param name="weightDecay">The L2 coefficient added to the gradient.</param>
    /// <param name="schedule">The learning rate's schedule, advanced once per step, or null for a constant one.</param>
    internal ReferenceSgdOptimizer(IFullModel<T, Tensor<T>, Tensor<T>>? model, double learningRate, double momentum, double weightDecay,
        LearningRateSchedulers.ILearningRateScheduler? schedule = null)
        : base(model, new MomentumOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            InitialMomentum = momentum,
            UseAdaptiveMomentum = false,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
            LearningRateScheduler = schedule,
            SchedulerStepMode = LearningRateSchedulers.SchedulerStepMode.StepPerBatch,
        })
    {
        _weightDecay = weightDecay;
    }

    // The compiled momentum kernel adds no weight decay.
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
            if (_weightDecay != 0)
                gradient = Engine.TensorAdd(gradient, Engine.TensorMultiplyScalar(parameter, NumOps.FromDouble(_weightDecay)));

            // Only the scratch tensors can belong to this step's arena. The velocity survives its rewind.
            if (!_velocity.TryGetValue(parameter, out var velocity))
            {
                using (TensorArena.Suspend())
                    velocity = CreateOptimizerStateTensor(parameter.Shape.ToArray(),
                        typeof(T) == typeof(float) && Engine is DirectGpuTensorEngine);
                _velocity.Add(parameter, velocity);
                Engine.TensorCopy(gradient, velocity);
            }
            else
            {
                Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(velocity, CurrentMomentum), gradient), velocity);
            }

            Engine.TensorSubtractInPlace(parameter, Engine.TensorMultiplyScalar(velocity, CurrentLearningRate));
        }
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _velocity.Clear();
    }
}
