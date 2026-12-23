namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for DP-CTGAN, CTGAN trained with clipped and noised critic gradients.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// DP-CTGAN trains CTGAN's critic with:
/// - <b>Per-example gradient clipping</b>: bounds the influence of each critic example
/// - <b>Gaussian noise injection</b>: adds noise to the clipped gradients
/// </para>
/// <para>
/// <b>Not differentially private yet.</b> No valid privacy accounting exists for this implementation, so fitting throws
/// unless <see cref="AllowNonPrivateTraining"/> is set, and no epsilon is reported.
/// </para>
/// <para>
/// <b>For Beginners:</b> DP-CTGAN generates fake data while adding noise during training. Do not rely on it to protect
/// real people: how much it protects has not been established.
///
/// Example:
/// <code>
/// var options = new DPCTGANOptions&lt;double&gt;
/// {
///     AllowNonPrivateTraining = true,   // no privacy guarantee
///     ClipNorm = 1.0,       // Gradient clip bound
///     Epochs = 300
/// };
/// var dpctgan = new DPCTGANGenerator&lt;double&gt;(options);
/// </code>
/// </para>
/// </remarks>
public class DPCTGANOptions<T> : SyntheticDataGeneratorOptions<T>
{
    /// <summary>Initializes a new instance with the default settings.</summary>
    public DPCTGANOptions()
    {
    }

    /// <summary>Initializes a new instance by copying every setting of another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public DPCTGANOptions(DPCTGANOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Epsilon = other.Epsilon;
        Delta = other.Delta;
        ClipNorm = other.ClipNorm;
        NoiseMultiplier = other.NoiseMultiplier;
        EmbeddingDimension = other.EmbeddingDimension;
        GeneratorDimensions = (int[])other.GeneratorDimensions.Clone();
        DiscriminatorDimensions = (int[])other.DiscriminatorDimensions.Clone();
        BatchSize = other.BatchSize;
        Epochs = other.Epochs;
        LearningRate = other.LearningRate;
        GradientPenaltyWeight = other.GradientPenaltyWeight;
        PacSize = other.PacSize;
        VGMModes = other.VGMModes;
        DiscriminatorDropout = other.DiscriminatorDropout;
        GumbelTemperature = other.GumbelTemperature;
        DiscriminatorSteps = other.DiscriminatorSteps;
        AllowNonPrivateTraining = other.AllowNonPrivateTraining;
    }

    /// <summary>
    /// Gets or sets the epsilon the noise level is derived from when <see cref="NoiseMultiplier"/> is 0.
    /// </summary>
    /// <value>The epsilon value, defaulting to 3.0.</value>
    /// <remarks>
    /// <para>
    /// This only sets how much noise is added. It is not a privacy guarantee: see <see cref="AllowNonPrivateTraining"/>.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A lower value adds more noise and lowers the quality of the generated data.
    /// </para>
    /// </remarks>
    public double Epsilon { get; set; } = 3.0;

    /// <summary>
    /// Gets or sets the delta the noise level is derived from when <see cref="NoiseMultiplier"/> is 0.
    /// </summary>
    /// <value>The delta value, defaulting to 1e-5.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A smaller delta adds slightly more noise. Like <see cref="Epsilon"/> it states no guarantee.
    /// </para>
    /// </remarks>
    public double Delta { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets the L2 norm clipping bound for per-sample gradients.
    /// </summary>
    /// <value>The clipping norm, defaulting to 1.0.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This limits how much any single training sample can
    /// influence the model. Lower values mean slower learning.
    /// </para>
    /// </remarks>
    public double ClipNorm { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the noise multiplier for Gaussian mechanism.
    /// </summary>
    /// <value>The noise multiplier, defaulting to 0 (auto-computed from epsilon/delta).</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If set to 0, the noise level is automatically calculated
    /// from epsilon and delta. Set manually only if you know what you're doing.
    /// </para>
    /// </remarks>
    public double NoiseMultiplier { get; set; } = 0;

    /// <summary>
    /// Gets or sets the dimension of the random noise vector.
    /// </summary>
    /// <value>The embedding dimension, defaulting to 128.</value>
    public int EmbeddingDimension { get; set; } = 128;

    /// <summary>
    /// Gets or sets the hidden layer sizes for the generator.
    /// </summary>
    /// <value>Array of layer dimensions. Defaults to [256, 256].</value>
    public int[] GeneratorDimensions { get; set; } = [256, 256];

    /// <summary>
    /// Gets or sets the hidden layer sizes for the discriminator.
    /// </summary>
    /// <value>Array of layer dimensions. Defaults to [256, 256].</value>
    public int[] DiscriminatorDimensions { get; set; } = [256, 256];

    /// <summary>
    /// Gets or sets the training batch size.
    /// </summary>
    /// <value>The batch size, defaulting to 500.</value>
    public int BatchSize { get; set; } = 500;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <value>The number of epochs, defaulting to 300.</value>
    public int Epochs { get; set; } = 300;

    /// <summary>
    /// Gets or sets the learning rate.
    /// </summary>
    /// <value>The learning rate, defaulting to 2e-4.</value>
    public double LearningRate { get; set; } = 2e-4;

    /// <summary>
    /// Gets or sets the gradient penalty weight.
    /// </summary>
    /// <value>The penalty weight, defaulting to 10.0.</value>
    public double GradientPenaltyWeight { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets the PacGAN packing size.
    /// </summary>
    /// <value>The packing size, defaulting to 10.</value>
    public int PacSize { get; set; } = 10;

    /// <summary>
    /// Gets or sets the number of VGM modes.
    /// </summary>
    /// <value>Number of modes, defaulting to 10.</value>
    public int VGMModes { get; set; } = 10;

    /// <summary>
    /// Gets or sets the discriminator dropout rate.
    /// </summary>
    /// <value>The dropout rate, defaulting to 0.5.</value>
    public double DiscriminatorDropout { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the Gumbel-softmax temperature of the generator's mode and discrete-column heads.
    /// </summary>
    /// <value>Defaults to 0.2, the <c>gumbel_softmax(tau=0.2)</c> of the sdv-dev/CTGAN code DP-CTGAN builds on.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> During training the generator's category outputs are noisy, nearly one-hot samples
    /// instead of smooth probabilities, so the critic sees rows that look like real one-hot data. Lower values make
    /// the samples closer to one-hot.
    /// </para>
    /// </remarks>
    public double GumbelTemperature { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets the number of discriminator steps per generator step.
    /// </summary>
    /// <value>Discriminator steps, defaulting to 1.</value>
    public int DiscriminatorSteps { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether to train even though the output will not be differentially private.
    /// </summary>
    /// <value>Defaults to <c>false</c>: fitting throws instead of returning data that only looks protected.</value>
    /// <remarks>
    /// <para>DP-CTGAN clips and noises the critic's gradients, but its privacy accounting is not valid yet and its encoder
    /// is fitted on the raw data, so no epsilon can be stated for its output.</para>
    /// <para>
    /// <b>For Beginners:</b> Leave this off when the data describes real people. Turn it on only for data that needs no
    /// protection, and never describe the result as private.
    /// </para>
    /// </remarks>
    public bool AllowNonPrivateTraining { get; set; }
}
