using AiDotNet.Models.Options;

namespace AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;

/// <summary>
/// Configuration options for <see cref="MCDropoutNeuralNetwork{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// Introduced by issue #2090: the sample count was a constructor parameter, so the model
/// advertised no configuration surface and the value could not be set through an options object.
/// </para>
/// </remarks>
public class MCDropoutNeuralNetworkOptions : ModelHyperparameterOptions
{
    /// <summary>
    /// Gets or sets how many forward passes with dropout left ON are averaged to estimate a
    /// prediction and its uncertainty. Default: 50.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dropout normally switches off during prediction. Monte-Carlo dropout
    /// deliberately leaves it on and predicts several times, so each pass uses a slightly different
    /// subset of the network. The spread across those passes is the model's uncertainty, and more
    /// passes make that estimate steadier at proportionally more work.
    /// </para>
    /// <para>
    /// Deliberately NOT shared with <see cref="BayesianNeuralNetworkOptions"/>, which publishes 30
    /// for the same-named knob: a shared base would have to pick one of the two and silently change
    /// the other model.
    /// </para>
    /// </remarks>
    public int NumSamples { get; set; } = 50;

    /// <summary>
    /// Gets or sets the probability with which each dropout layer the model inserts drops a unit. Default: 0.1.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Gal and Ghahramani (2016) place dropout before every weight layer and keep it on at prediction time; this is
    /// the rate of those layers. The default is the library's Monte Carlo dropout rate
    /// (<see cref="AiDotNet.Models.Options.UncertaintyQuantificationOptions.MonteCarloDropoutRate"/>). A network whose
    /// custom layers already contain <see cref="AiDotNet.UncertaintyQuantification.Layers.MCDropoutLayer{T}"/>
    /// keeps its own rates and ignores this one.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A higher rate switches off more of the network on each pass, so the passes disagree
    /// more and the reported uncertainty is larger.
    /// </para>
    /// </remarks>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets how many layers, counted from the input, run without Monte Carlo dropout. Null (the default) or 0
    /// samples the whole network.
    /// </summary>
    /// <value>The number of layers without sampling, or null (the default) for none.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The first layers can work as a normal network that reads the input, so that only the
    /// layers after them express uncertainty (Kendall et al. 2017, Bayesian SegNet).</para>
    /// </remarks>
    public int? EncoderLayerCount { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="NumSamples"/> is not at least one, <see cref="DropoutRate"/> is outside [0, 1), or
    /// <see cref="EncoderLayerCount"/> is negative.
    /// </exception>
    public void Validate()
    {
        Require(NumSamples, nameof(NumSamples));
        if (double.IsNaN(DropoutRate) || DropoutRate < 0.0 || DropoutRate >= 1.0)
            throw new ArgumentException(
                $"{nameof(MCDropoutNeuralNetworkOptions)}.{nameof(DropoutRate)} is {DropoutRate.ToString(System.Globalization.CultureInfo.InvariantCulture)}, but it must lie in [0, 1).",
                OptionsParameterName);
        if (EncoderLayerCount is < 0)
            throw new ArgumentException(
                $"{nameof(MCDropoutNeuralNetworkOptions)}.{nameof(EncoderLayerCount)} is {EncoderLayerCount}, but it must not be negative.",
                OptionsParameterName);
    }
}
