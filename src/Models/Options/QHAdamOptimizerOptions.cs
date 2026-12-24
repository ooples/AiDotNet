namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of <see cref="AiDotNet.Optimizers.QHAdamOptimizer{T, TInput, TOutput}"/>, quasi-hyperbolic Adam.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type of the model being optimized.</typeparam>
/// <typeparam name="TOutput">The output data type of the model being optimized.</typeparam>
/// <remarks>
/// <para>
/// The defaults are those Ma and Yarats recommend in "Quasi-hyperbolic momentum and Adam for deep learning" (2019).
/// </para>
/// <para>
/// <b>For Beginners:</b> Start with the defaults and tune only the learning rate.
/// </para>
/// </remarks>
public class QHAdamOptimizerOptions<T, TInput, TOutput> : GradientBasedOptimizerOptions<T, TInput, TOutput>
{
    /// <summary>Initializes QHAdam options with the paper's defaults.</summary>
    public QHAdamOptimizerOptions()
    {
    }

    /// <summary>Creates a complete copy of an existing QHAdam options instance.</summary>
    /// <param name="other">The options instance to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public QHAdamOptimizerOptions(QHAdamOptimizerOptions<T, TInput, TOutput> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        CopyInheritedPropertiesFrom(other);
        BatchSize = other.BatchSize;
        InitialLearningRate = other.InitialLearningRate;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        Epsilon = other.Epsilon;
        Nu1 = other.Nu1;
        Nu2 = other.Nu2;
        LearningRateIncreaseFactor = other.LearningRateIncreaseFactor;
        LearningRateDecreaseFactor = other.LearningRateDecreaseFactor;
        MinLearningRate = other.MinLearningRate;
        MaxLearningRate = other.MaxLearningRate;
    }

    /// <summary>
    /// Gets or sets the batch size for mini-batch gradient descent.
    /// </summary>
    /// <value>A positive integer, defaulting to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The batch size controls how many examples the optimizer looks at
    /// before making an update to the model. The default of 32 is a good balance for QHAdam.</para>
    /// </remarks>
    public int BatchSize { get; set; } = 32;

    /// <summary>Gets or sets the learning rate.</summary>
    /// <value>Defaults to 0.001.</value>
    public override double InitialLearningRate { get; set; } = 0.001;

    /// <summary>Gets or sets how much of the average gradient each step keeps.</summary>
    /// <value>Defaults to 0.995.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The optimizer smooths its steps by remembering earlier ones. Values near 1 remember
    /// longer.
    /// </para>
    /// </remarks>
    public double Beta1 { get; set; } = 0.995;

    /// <summary>Gets or sets how much of the average squared gradient each step keeps.</summary>
    /// <value>Defaults to 0.999.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The optimizer remembers how large the gradients were, to choose a fitting step for each
    /// weight. Values near 1 remember longer.
    /// </para>
    /// </remarks>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>Gets or sets what is added to the divisor of a step, against division by zero.</summary>
    /// <value>Defaults to 1e-8.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A tiny number that prevents a division by zero. There is almost never a reason to change
    /// it.
    /// </para>
    /// </remarks>
    public double Epsilon { get; set; } = 1e-8;

    /// <summary>
    /// Gets or sets the weight of the average gradient in a step, from 0 to 1. The current gradient has the rest.
    /// </summary>
    /// <value>Defaults to 0.7. With 1 for both weights the optimizer is Adam.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This mixes the newest gradient with the remembered average. At 0 only the newest counts,
    /// at 1 only the average.
    /// </para>
    /// </remarks>
    public double Nu1 { get; set; } = 0.7;

    /// <summary>
    /// Gets or sets the weight of the average squared gradient in a step, from 0 to 1. The current one has the rest.
    /// </summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This mixes the newest squared gradient with the remembered average. At 1 only the
    /// average counts, as in Adam.
    /// </para>
    /// </remarks>
    public double Nu2 { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the factor by which to increase the learning rate when the loss is consistently decreasing.
    /// </summary>
    /// <value>The learning rate increase factor, defaulting to 1.05.</value>
    /// <remarks>
    /// <para>
    /// Only consulted when <see cref="OptimizationAlgorithmOptions{T, TInput, TOutput}.UseAdaptiveLearningRate"/>
    /// is enabled. This outer adaptation is an AiDotNet convenience shared by every gradient optimizer, not part
    /// of the QHAdam paper.
    /// </para>
    /// <para><b>For Beginners:</b> This is like speeding up when the path ahead is straight and clear. The
    /// default of 1.05 raises the learning rate by 5% after an epoch that went well.</para>
    /// </remarks>
    public double LearningRateIncreaseFactor { get; set; } = 1.05;

    /// <summary>
    /// Gets or sets the factor by which to decrease the learning rate when the loss is increasing or oscillating.
    /// </summary>
    /// <value>The learning rate decrease factor, defaulting to 0.95.</value>
    /// <remarks>
    /// <para>
    /// Only consulted when <see cref="OptimizationAlgorithmOptions{T, TInput, TOutput}.UseAdaptiveLearningRate"/>
    /// is enabled.
    /// </para>
    /// <para><b>For Beginners:</b> This is like slowing down when the path gets tricky. The default of 0.95 cuts
    /// the learning rate by 5% after an epoch that went badly.</para>
    /// </remarks>
    public double LearningRateDecreaseFactor { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets the minimum allowed learning rate during adaptive adjustments.
    /// </summary>
    /// <value>The minimum learning rate, defaulting to 1e-5 (0.00001).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A floor on how slow learning can get, so the model never grinds to a halt
    /// taking infinitesimally small steps.</para>
    /// </remarks>
    public override double MinLearningRate { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets the maximum allowed learning rate during adaptive adjustments.
    /// </summary>
    /// <value>The maximum learning rate, defaulting to 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A ceiling on how fast learning can get, so the model never takes such a large
    /// step that it overshoots the solution.</para>
    /// </remarks>
    public override double MaxLearningRate { get; set; } = 0.1;

    /// <summary>Checks that the settings describe a working optimizer. The optimizer calls it when it is created.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting lies outside its range.</exception>
    public void Validate()
    {
        // Written so that NaN is refused too.
        if (BatchSize <= 0) throw new ArgumentOutOfRangeException(nameof(BatchSize), BatchSize, "BatchSize must be positive.");
        if (!(InitialLearningRate >= 0)) throw new ArgumentOutOfRangeException(nameof(InitialLearningRate), InitialLearningRate, "InitialLearningRate can't be negative.");
        if (!(Beta1 >= 0 && Beta1 < 1)) throw new ArgumentOutOfRangeException(nameof(Beta1), Beta1, "Beta1 must lie in [0, 1).");
        if (!(Beta2 >= 0 && Beta2 < 1)) throw new ArgumentOutOfRangeException(nameof(Beta2), Beta2, "Beta2 must lie in [0, 1).");
        if (!(Nu1 >= 0 && Nu1 <= 1)) throw new ArgumentOutOfRangeException(nameof(Nu1), Nu1, "Nu1 must lie in [0, 1].");
        if (!(Nu2 >= 0 && Nu2 <= 1)) throw new ArgumentOutOfRangeException(nameof(Nu2), Nu2, "Nu2 must lie in [0, 1].");
        if (!(Epsilon >= 0)) throw new ArgumentOutOfRangeException(nameof(Epsilon), Epsilon, "Epsilon can't be negative.");
    }
}
