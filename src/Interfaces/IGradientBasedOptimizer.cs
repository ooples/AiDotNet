using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Interfaces;

/// <summary>
/// Defines an interface for optimization algorithms that use gradients to find the best parameters for a model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <typeparam name="TInput">The type of input data (e.g., Matrix&lt;T&gt; for regression, Tensor&lt;T&gt; for neural networks).</typeparam>
/// <typeparam name="TOutput">The type of output data (e.g., Vector&lt;T&gt; for regression, Tensor&lt;T&gt; for neural networks).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> This interface defines methods for algorithms that help machine learning models learn efficiently.
/// 
/// Imagine you're trying to find the lowest point in a hilly landscape while blindfolded:
/// - You can feel which way is downhill from your current position (this is the "gradient")
/// - You take steps in the downhill direction to try to reach the lowest point
/// - Sometimes you might take bigger steps, sometimes smaller steps
/// - You need to decide how far to step each time
/// 
/// In machine learning:
/// - The "hills" represent how wrong your model's predictions are
/// - The "lowest point" is where your model makes the fewest mistakes
/// - The "gradient" tells you which direction to adjust your model's parameters
/// - The "optimizer" decides how big of an adjustment to make
/// 
/// Gradient-based optimizers are special because they use this directional information (the gradient)
/// to make smarter adjustments to your model, helping it learn faster and better than if you were
/// just making random changes.
/// 
/// Common examples include:
/// - Gradient Descent: Takes simple steps in the downhill direction
/// - Adam: A more sophisticated approach that adapts the step size for each parameter
/// - RMSProp: Adjusts step sizes based on recent gradient history
/// </remarks>
[AiDotNet.Configuration.YamlConfigurable("GradientBasedOptimizer")]
public interface IGradientBasedOptimizer<T, TInput, TOutput> : IOptimizer<T, TInput, TOutput>
{
    /// <summary>
    /// Gets the optimizer's current learning rate, which may have been adjusted by a scheduler.
    /// </summary>
    double GetCurrentLearningRate();

    /// <summary>
    /// Performs a parameter update step using the optimizer's update rule and the provided
    /// training context. This is the unified entry point for tape-based training that supports
    /// both first-order and second-order optimizers via the Liskov Substitution Principle.
    /// </summary>
    /// <param name="context">The training step context containing parameters, gradients, loss,
    /// and optional re-evaluation/HVP capabilities for second-order optimizers.</param>
    /// <remarks>
    /// <para>
    /// This replaces PyTorch's <c>optimizer.step(closure=...)</c> with a structured, type-safe
    /// context object. First-order optimizers (Adam, SGD, etc.) read <c>context.Parameters</c>
    /// and <c>context.Gradients</c>, update parameters in-place, and ignore the rest.
    /// Second-order optimizers (L-BFGS, Trust Region) additionally call <c>context.Reevaluate()</c>
    /// for line search and <c>context.HessianVectorProduct()</c> for curvature information.
    /// </para>
    /// <para><b>For Beginners:</b> After the gradient tape figures out how to improve each parameter,
    /// this method actually applies those improvements. Different optimizers apply them differently —
    /// Adam uses adaptive learning rates per parameter, SGD uses a fixed rate, L-BFGS explores
    /// multiple step sizes to find the best one.
    /// </para>
    /// </remarks>
    void Step(TapeStepContext<T> context);

    /// <summary>
    /// Gets the gradients computed during the last optimization step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides access to the gradients (partial derivatives) calculated
    /// during the most recent optimization. Essential for distributed training, gradient clipping,
    /// and debugging.
    /// </para>
    /// <para><b>For Beginners:</b> Gradients are "directions" showing how to adjust each parameter
    /// to improve the model. This property lets you see those directions after optimization runs.
    /// </para>
    /// <para><b>Industry Standard:</b>
    /// PyTorch, TensorFlow, and JAX all expose gradients for features like gradient clipping,
    /// true Distributed Data Parallel (DDP), and gradient compression.
    /// </para>
    /// </remarks>
    /// <value>
    /// Vector of gradients for each parameter. Returns empty vector if no optimization performed yet.
    /// </value>
    Vector<T> LastComputedGradients { get; }

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This indicates whether the optimizer can update parameters
    /// directly on the GPU without transferring data to the CPU. GPU updates are much faster
    /// for large models.</para>
    /// </remarks>
    bool SupportsGpuUpdate { get; }

    /// <summary>
    /// Disposes GPU-allocated optimizer state.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Frees GPU memory used by the optimizer's internal state.
    /// Call this when you're done training or want to reclaim GPU memory.</para>
    /// </remarks>
    void DisposeGpuState();
}
