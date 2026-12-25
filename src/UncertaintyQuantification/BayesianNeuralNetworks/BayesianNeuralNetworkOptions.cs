using AiDotNet.Models.Options;

namespace AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;

/// <summary>
/// Configuration options for <see cref="BayesianNeuralNetwork{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// Introduced by issue #2090: the sample count was a constructor parameter, so the model
/// advertised no configuration surface and the value could not be set through an options object.
/// </para>
/// </remarks>
public class BayesianNeuralNetworkOptions : ModelHyperparameterOptions
{
    /// <summary>
    /// Gets or sets how many forward passes are averaged to estimate a prediction and its
    /// uncertainty. Default: 30.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A Bayesian network does not have one fixed set of weights — it has a
    /// distribution over them. To predict, it draws several different weight samples, runs the
    /// input through each, and looks at the spread of the answers. More samples give a steadier
    /// estimate and a better sense of how unsure the model is, at proportionally more work.
    /// </para>
    /// <para>
    /// Deliberately NOT shared with <see cref="MCDropoutNeuralNetworkOptions"/>, which publishes 50
    /// for the same-named knob: a shared base would have to pick one of the two and silently change
    /// the other model.
    /// </para>
    /// </remarks>
    public int NumSamples { get; set; } = 30;

    /// <summary>
    /// The number of training examples N the weight prior's complexity cost is spread over (Blundell et al. 2015,
    /// eq. 8: KL/M per minibatch over M minibatches, i.e. KL/N per example). Null (the default) takes N from the fit
    /// data: the training set of the optimizer fitting the model (under data parallelism, every rank's training set
    /// together), else the examples of each Train call.
    /// </summary>
    public int? TrainingSetSize { get; set; }

    /// <summary>
    /// Gets or sets how many layers, counted from the input, use the mean of their weights instead of
    /// samples. Null (the default) or 0 samples every Bayesian layer.
    /// </summary>
    /// <value>The number of layers without sampling, or null (the default) for none.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The first layers can work as a normal network that reads the input, so that only the
    /// layers after them express uncertainty.</para>
    /// </remarks>
    public int? EncoderLayerCount { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="NumSamples"/> is not at least one.
    /// </exception>
    public void Validate()
    {
        Require(NumSamples, nameof(NumSamples));
        if (TrainingSetSize is <= 0)
            throw new ArgumentOutOfRangeException(nameof(TrainingSetSize), TrainingSetSize,
                $"{nameof(BayesianNeuralNetworkOptions)}.{nameof(TrainingSetSize)} must be positive when set.");
        if (EncoderLayerCount is < 0)
            throw new ArgumentException(
                $"{nameof(BayesianNeuralNetworkOptions)}.{nameof(EncoderLayerCount)} is {EncoderLayerCount}, but it must not be negative.",
                OptionsParameterName);
    }
}
