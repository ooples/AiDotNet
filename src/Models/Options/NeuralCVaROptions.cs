namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the NeuralCVaR model.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> These options set the size of the neural network that
/// predicts CVaR (expected shortfall). More layers or larger layers increase
/// model capacity but can overfit if you don’t have enough data.
/// </para>
/// </remarks>
public class NeuralCVaROptions<T> : RiskModelOptions<T>
{
    /// <summary>
    /// Number of hidden layers in the network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each hidden layer adds another step of processing.
    /// More layers allow more complex patterns but slow training.
    /// </para>
    /// </remarks>
    public int HiddenLayers { get; set; } = 2;

    /// <summary>
    /// Size of hidden layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the width of each hidden layer.
    /// Larger values make the model stronger but more expensive.
    /// </para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 64;

    /// <summary>
    /// Fraction of each training call's rows held out to select the best iterate (0 disables the selection).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each Train call steps on the other rows and keeps whichever of the best iterate so far and the new one has the
    /// lower joint VaR / expected-shortfall loss on the held-out rows. The default 0 trains on every row with no
    /// selection, as Barrera et al. (2026) do (they report no validation split and score on an independent test
    /// sample). With little data and features that explain little of the loss, a fraction such as 0.2 keeps the
    /// network from fitting individual tail rows, which otherwise drags the expected-shortfall head below the
    /// expected shortfall.
    /// </para>
    /// <para><b>For Beginners:</b> Part of the data is kept aside to check the model is learning the risk of the data
    /// as a whole rather than memorizing individual losses; the model keeps its best version by that check.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated training steps use batches too small to hold out a row (fewer than 1 / ValidationFraction rows) and the default 0 holds none out, so no fraction acts there; NeuralCVaRObjectiveTests covers it.")]
    public double ValidationFraction { get; set; } = 0.0;

    /// <summary>
    /// Validates the NeuralCVaR options.
    /// </summary>
    /// <exception cref="ArgumentException">An option is out of range.</exception>
    public void Validate()
    {
        if (ConfidenceLevel <= 0 || ConfidenceLevel >= 1)
            throw new ArgumentException("ConfidenceLevel must be between 0 and 1.", nameof(ConfidenceLevel));
        if (TimeHorizon < 1)
            throw new ArgumentException("TimeHorizon must be at least 1.", nameof(TimeHorizon));
        if (NumFeatures < 1)
            throw new ArgumentException("NumFeatures must be at least 1.", nameof(NumFeatures));
        if (HiddenLayers < 1)
            throw new ArgumentException("HiddenLayers must be at least 1.", nameof(HiddenLayers));
        if (HiddenDimension < 1)
            throw new ArgumentException("HiddenDimension must be at least 1.", nameof(HiddenDimension));
        if (double.IsNaN(ValidationFraction) || ValidationFraction < 0 || ValidationFraction >= 1)
            throw new ArgumentException("ValidationFraction must be in [0, 1).", nameof(ValidationFraction));
    }
}
