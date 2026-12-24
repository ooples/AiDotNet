using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Optimizers.Fused;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Detection;

/// <summary>
/// <c>torch.optim.Adam</c> with its <c>weight_decay</c>: the decay is added to the gradient, unlike AdamW's, so the moments see it.
/// </summary>
internal sealed class ReferenceAdamOptimizer<T> : AdamOptimizer<T, Tensor<T>, Tensor<T>>, IFusedOptimizerSpec
{
    private readonly double _weightDecay;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="model">The model it trains.</param>
    /// <param name="learningRate">The learning rate.</param>
    /// <param name="weightDecay">The L2 coefficient added to the gradient.</param>
    /// <param name="schedule">The learning rate's schedule, advanced once per step, or null for a constant one.</param>
    internal ReferenceAdamOptimizer(IFullModel<T, Tensor<T>, Tensor<T>> model, double learningRate, double weightDecay,
        ILearningRateScheduler? schedule = null)
        : base(model, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            UseAMSGrad = false,
            UseAdaptiveBetas = false,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
            LearningRateScheduler = schedule,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        })
    {
        _weightDecay = weightDecay;
    }

    // The compiled Adam kernel adds no weight decay to the gradient.
    bool IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out FusedOptimizerConfig config)
    {
        config = default;
        return false;
    }

    /// <inheritdoc/>
    protected override void StepCore(TapeStepContext<T> context)
    {
        if (_weightDecay != 0)
            foreach (var parameter in context.Parameters)
                if (context.Gradients.TryGetValue(parameter, out var gradient))
                    context.Gradients[parameter] = Engine.TensorAdd(gradient, Engine.TensorMultiplyScalar(parameter, NumOps.FromDouble(_weightDecay)));
        base.StepCore(context);
    }
}
