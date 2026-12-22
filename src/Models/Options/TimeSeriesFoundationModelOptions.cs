namespace AiDotNet.Models.Options;

/// <summary>
/// Base class for the options of time-series foundation models: the settings every one of them reads.
/// </summary>
/// <remarks>
/// <para>
/// A property belongs here only when every foundation model reads it. A setting that some models use (a context length,
/// a patch length, a layer count) is declared by those models' own options, so that no model offers a setting that does
/// nothing. The settings of the classical models, such as lag order or an intercept, are on
/// <see cref="TimeSeriesRegressionOptions{T}"/>.
/// </para>
/// <para><b>For Beginners:</b> A foundation model is a large network that forecasts many kinds of series. Each model has
/// its own options class with the values from its paper; this class holds what they share.</para>
/// </remarks>
public abstract class TimeSeriesFoundationModelOptions : ModelOptions
{
    private double? _dropoutRate;

    /// <summary>Initializes the shared settings; each model's options assign its published dropout rate.</summary>
    protected TimeSeriesFoundationModelOptions()
    {
    }

    /// <summary>Copies the shared settings, the random seed included.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    protected TimeSeriesFoundationModelOptions(TimeSeriesFoundationModelOptions other) : base(other)
    {
        _dropoutRate = other._dropoutRate;
    }

    /// <summary>
    /// Gets or sets the dropout probability applied during training.
    /// </summary>
    /// <value>Zero, no dropout, unless the model's options assign another default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Dropout switches off a random part of the network at each training step, which keeps it
    /// from memorizing the training data. 0.1 switches off a tenth.</para>
    /// </remarks>
    public double DropoutRate
    {
        get => _dropoutRate ?? PublishedDropoutRate;
        set => _dropoutRate = value;
    }

    /// <summary>The dropout rate while none is assigned, for models whose published rate depends on their size.</summary>
    private protected virtual double PublishedDropoutRate => 0.0;

    /// <summary>
    /// Checks the settings, throwing when one is out of range. Derived options override it to check their own settings
    /// and call this one.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <see cref="DropoutRate"/> is not in [0, 1).</exception>
    public virtual void Validate()
    {
        if (double.IsNaN(DropoutRate) || DropoutRate < 0.0 || DropoutRate >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(DropoutRate), DropoutRate, "The dropout rate must be in [0, 1).");
    }
}
