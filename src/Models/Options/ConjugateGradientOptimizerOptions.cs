namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the Conjugate Gradient optimization algorithm, which is used to train machine learning models.
/// </summary>
/// <remarks>
/// <para>
/// The Conjugate Gradient method is an advanced optimization algorithm that often converges faster than
/// standard gradient descent. It uses information from previous iterations to determine more efficient search directions,
/// making it particularly effective for problems with many parameters.
/// </para>
/// <para><b>For Beginners:</b> Think of training a machine learning model like finding the lowest point in a valley.
/// The Conjugate Gradient method is like a smart hiker who remembers previous paths they've taken and uses that
/// information to find shortcuts to the bottom. This is often faster than basic methods that only look at the
/// current slope. This class lets you control how this "smart hiker" behaves - how big steps they take, when they
/// decide they're close enough to the bottom, and how many attempts they'll make before giving up.</para>
/// </remarks>
public class ConjugateGradientOptimizerOptions<T, TInput, TOutput> : GradientBasedOptimizerOptions<T, TInput, TOutput>
{
    /// <summary>
    /// Initializes a new instance of the ConjugateGradientOptimizerOptions class with appropriate defaults.
    /// </summary>
    public ConjugateGradientOptimizerOptions()
    {
        // A second-order or line-search method sizes its step from curvature (a Hessian, curvature pairs, a line
        // search or a trust radius). Clipping the gradient breaks that: the Newton system and the s/y pairs then
        // describe a different function. SciPy and torch.optim.LBFGS never clip; opt in explicitly if wanted.
        EnableGradientClipping = false;
        DefaultMaxIterations = 1000;

        // Nonlinear conjugate gradient needs a far stricter curvature condition than a
        // quasi-Newton method does: the recursion only produces a descent direction when the
        // line search is accurate, so the permissive 0.9 that suits BFGS starves it.
        // Nocedal and Wright recommend 0.1 for this family (Numerical Optimization, 2nd ed.,
        // section 5.2), and it is the difference between converging and exhausting the budget.
        WolfeCurvatureConstant = 0.1;
    }

    /// <summary>
    /// Gets or sets whether a training step backtracks along its Conjugate gradient step when the full step does not lower the loss.
    /// </summary>
    /// <value><c>true</c> by default.</value>
    /// <remarks>
    /// <para>
    /// Conjugate gradient produces a DIRECTION; nonlinear conjugate gradient is defined with a line search choosing the step length (Nocedal and Wright, section 5.2). The full step along it is not guaranteed to improve anything: with
    /// the default rate 0.1 on <c>f(x) = 10x^2</c>, the first step from <c>x = 1</c> uses gradient 20 and lands on <c>x = -1</c>, and later steps oscillate rather than converge. A training step
    /// (<c>Train</c>, which has no line search of its own) therefore halves the step until it satisfies the Armijo
    /// condition (Nocedal and Wright, Algorithm 3.1), the safeguard BFGS and L-BFGS use, and keeps the parameters
    /// when no halving lowers the loss. <c>Optimize</c> and <c>Minimize</c> run their own line search and do not
    /// read this. Turning it off makes every training step exactly <c>lr</c> along the direction.
    /// </para>
    /// <para><b>For Beginners:</b> "Take the step, and if it made things worse, take a smaller one instead". It costs
    /// an extra forward pass per attempt. Leave it on unless you are matching another framework's fixed-step behaviour.
    /// </para>
    /// </remarks>
    public bool UseLineSearch { get; set; } = true;

    /// <summary>
    /// Gets or sets how many times a failing training step is halved before it is rejected outright.
    /// </summary>
    /// <value>A positive integer, defaulting to 20.</value>
    /// <remarks>
    /// <para>
    /// Backtracking terminates on its own for a genuine descent direction, so this bound only matters when the
    /// direction is not one. The default of 20 takes the step below 1e-6 of its original length (0.5^20).
    /// </para>
    /// <para><b>For Beginners:</b> How many times to try a smaller step before giving up on this one and leaving the
    /// parameters where they were. You rarely need to change it.
    /// </para>
    /// </remarks>
    public int MaxLineSearchIterations { get; set; } = 20;

    /// <summary>
    /// Gets or sets the batch size for gradient computation.
    /// </summary>
    /// <value>A positive integer for mini-batch size, or -1 for full batch (default).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The batch size controls how many examples are used to calculate gradients.
    /// Conjugate Gradient traditionally uses full-batch gradients (batch size -1) because the conjugate
    /// direction calculation (Fletcher-Reeves formula) requires consistent gradients between iterations.
    /// Using mini-batches can introduce noise that disrupts the conjugate property.</para>
    /// </remarks>
    public int BatchSize { get; set; } = -1;

    /// <summary>
    /// Gets or sets the initial learning rate, which controls the size of the first optimization steps.
    /// </summary>
    /// <value>The initial learning rate, defaulting to 0.1.</value>
    /// <remarks>
    /// <para>
    /// The learning rate determines how large of a step to take in the direction of the gradient.
    /// A larger value can speed up convergence but risks overshooting the optimal solution.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting how big the first steps are when searching for the lowest point.
    /// A value of 0.1 means taking moderate-sized steps at the beginning. If set too high (like 1.0), you might step
    /// right over the lowest point; if too low (like 0.001), it will take a very long time to reach the bottom.
    /// This value overrides the one from the parent class to provide a more appropriate default for the conjugate gradient method.</para>
    /// </remarks>
    public override double InitialLearningRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the minimum learning rate, which prevents the steps from becoming too small.
    /// </summary>
    /// <value>The minimum learning rate, defaulting to 0.000001 (1e-6).</value>
    /// <remarks>
    /// <para>
    /// If the learning rate becomes smaller than this value during adaptation, it will be reset to this minimum value.
    /// This prevents the algorithm from taking steps that are too small to make meaningful progress.
    /// </para>
    /// <para><b>For Beginners:</b> This sets a lower limit on how small the steps can become during training.
    /// The default (0.000001) ensures that even if the algorithm starts taking tiny steps, they won't become
    /// so small that progress effectively stops. This value overrides the one from the parent class to provide
    /// a more appropriate default for the conjugate gradient method.</para>
    /// </remarks>
    public override double MinLearningRate { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the maximum learning rate, which prevents the steps from becoming too large.
    /// </summary>
    /// <value>The maximum learning rate, defaulting to 1.0.</value>
    /// <remarks>
    /// <para>
    /// If the learning rate becomes larger than this value during adaptation, it will be capped at this maximum value.
    /// This prevents the algorithm from taking steps that are too large, which could cause instability.
    /// </para>
    /// <para><b>For Beginners:</b> This sets an upper limit on how big the steps can become during training.
    /// The default (1.0) ensures that even if the algorithm starts taking larger steps to speed up progress,
    /// they won't become so large that they cause the training to become unstable or miss the optimal solution.
    /// This value overrides the one from the parent class to provide a more appropriate default for the conjugate gradient method.</para>
    /// </remarks>
    public override double MaxLearningRate { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the factor by which to increase the learning rate when progress is good.
    /// </summary>
    /// <value>The learning rate increase factor, defaulting to 1.05 (5% increase).</value>
    /// <remarks>
    /// <para>
    /// When the algorithm is making good progress (error is decreasing), the learning rate can be increased
    /// by this factor to speed up convergence. A value greater than 1.0 means the learning rate will increase.
    /// </para>
    /// <para><b>For Beginners:</b> If the algorithm is making good progress toward finding the lowest point,
    /// it can try taking slightly bigger steps to get there faster. This setting controls how much bigger those
    /// steps become. The default (1.05) means each step can be up to 5% larger than the previous one when things
    /// are going well. A higher value like 1.1 would make the steps increase more quickly, potentially speeding up
    /// training but risking overshooting the optimal solution.</para>
    /// </remarks>
    public double LearningRateIncreaseFactor { get; set; } = 1.05;

    /// <summary>
    /// Gets or sets the factor by which to decrease the learning rate when progress stalls or errors increase.
    /// </summary>
    /// <value>The learning rate decrease factor, defaulting to 0.95 (5% decrease).</value>
    /// <remarks>
    /// <para>
    /// When the algorithm encounters difficulties (error increases or plateaus), the learning rate can be decreased
    /// by this factor to take more careful steps. A value less than 1.0 means the learning rate will decrease.
    /// </para>
    /// <para><b>For Beginners:</b> If the algorithm starts making mistakes or isn't improving, it will take
    /// smaller steps to be more careful. This setting controls how much smaller those steps become. The default (0.95)
    /// means each step will be 5% smaller than the previous one when progress stalls. A lower value like 0.8 would
    /// make the steps decrease more quickly, helping to recover from overshooting but potentially slowing down training.</para>
    /// </remarks>
    public double LearningRateDecreaseFactor { get; set; } = 0.95;
}
