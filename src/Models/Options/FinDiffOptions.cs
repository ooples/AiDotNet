namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for FinDiff, a diffusion model specialized for generating
/// realistic financial tabular data.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// FinDiff trains on the noise-prediction loss alone (Sattarov et al. 2023, Eq. 4). Every row is learned and made on
/// its own, so the order of the rows in time is not reproduced.
/// </para>
/// <para>
/// <b>For Beginners:</b> FinDiff generates realistic financial rows, such as bookings or loans, by learning how the
/// columns of a row belong together.
///
/// Example:
/// <code>
/// var options = new FinDiffOptions&lt;double&gt;
/// {
///     NumTimesteps = 500,
///     EnforcePositive = true,   // Amounts that are never below zero stay that way
///     Epochs = 300
/// };
/// var findiff = new FinDiffGenerator&lt;double&gt;(options);
/// </code>
/// </para>
/// <para>
/// Reference: "FinDiff: Diffusion Models for Financial Tabular Data Generation" (Sattarov et al., 2023)
/// </para>
/// </remarks>
public class FinDiffOptions<T> : SyntheticDataGeneratorOptions<T>
{
    /// <summary>
    /// Gets or sets the number of diffusion timesteps.
    /// </summary>
    /// <value>Number of timesteps, defaulting to 500.</value>
    public int NumTimesteps { get; set; } = 500;

    /// <summary>
    /// Has no effect: FinDiff trains on the noise-prediction loss alone and learns every row on its own.
    /// </summary>
    /// <value>Defaults to 5.0. The value is ignored.</value>
    /// <remarks>
    /// <para>
    /// Sattarov et al. 2023 (Eq. 4) train FinDiff on the noise-prediction loss alone. Earlier versions of this class
    /// added a temporal loss weighted by this value; the paper has none, so it was removed and this setting kept only so
    /// that existing code still compiles.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> you can leave this alone. Changing it does nothing; FinDiff treats each row of the table on
    /// its own and never compares neighbouring rows.
    /// </para>
    /// </remarks>
    [Obsolete("FinDiff has no temporal loss: it trains on the noise-prediction loss alone (Sattarov et al. 2023, Eq. 4). This value is ignored.")]
    public double TemporalWeight { get; set; } = 5.0;

    /// <summary>
    /// Gets or sets whether number columns without a value below zero in the training data get none in generated data.
    /// </summary>
    /// <value>True to raise such values to zero; defaults to false, since the paper has no such step.</value>
    /// <remarks>
    /// <para>
    /// The clamp runs after the generated rows are turned back into the table's own units (the inverse transform), and
    /// only on number columns whose training values are all zero or more. Columns that had a value below zero in the
    /// training data, and category columns, are left as generated.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> a diffusion model can produce a slightly negative number in a column that is never negative
    /// in reality, such as an amount or a count. Turn this on to replace such values with zero. It is off by default
    /// because the FinDiff paper does not do it.
    /// </para>
    /// </remarks>
    public bool EnforcePositive { get; set; } = false;

    /// <summary>
    /// Gets or sets the minimum beta for the noise schedule.
    /// </summary>
    /// <value>Beta start, defaulting to 1e-4.</value>
    public double BetaStart { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the maximum beta for the noise schedule.
    /// </summary>
    /// <value>Beta end, defaulting to 0.02.</value>
    public double BetaEnd { get; set; } = 0.02;

    /// <summary>
    /// Gets or sets the hidden layer dimensions for the denoiser MLP.
    /// </summary>
    /// <value>Array of layer dimensions. Defaults to [256, 256].</value>
    public int[] MLPDimensions { get; set; } = [256, 256];

    /// <summary>
    /// Gets or sets the timestep embedding dimension.
    /// </summary>
    /// <value>Embedding dimension, defaulting to 128.</value>
    public int TimestepEmbeddingDimension { get; set; } = 128;

    /// <summary>
    /// Gets or sets the training batch size.
    /// </summary>
    /// <value>The batch size, defaulting to 256.</value>
    public int BatchSize { get; set; } = 256;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <value>Number of epochs, defaulting to 300.</value>
    public int Epochs { get; set; } = 300;

    /// <summary>
    /// Gets or sets the learning rate.
    /// </summary>
    /// <value>The learning rate, defaulting to 1e-3.</value>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the number of VGM modes for continuous column transformation.
    /// </summary>
    /// <value>Number of modes, defaulting to 10.</value>
    public int VGMModes { get; set; } = 10;
}
