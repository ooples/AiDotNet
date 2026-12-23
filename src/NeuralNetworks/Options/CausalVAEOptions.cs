using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings of <see cref="CausalVAE{T}"/>. The defaults are those of the authors' program for the pendulum images, except
/// where a property says otherwise.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> You can leave everything as it is. Set <see cref="InitialGraph"/> when you already know which
/// concept causes which.
/// </para>
/// </remarks>
public class CausalVAEOptions : ModelHyperparameterOptions
{
    /// <summary>Creates options with the default settings.</summary>
    public CausalVAEOptions()
    {
        // The authors don't clip gradients.
        MaxGradNorm = 0;
    }

    /// <summary>The number of features behind each concept. Default: 4.</summary>
    public int ConceptSize { get; set; } = 4;

    /// <summary>The units of the hidden layers of the encoder. Default: 900 and 300.</summary>
    public int[] EncoderUnits { get; set; } = { 900, 300 };

    /// <summary>The units of the hidden layers of the decoder of each concept. Default: 300, 300 and 1024.</summary>
    public int[] DecoderUnits { get; set; } = { 300, 300, 1024 };

    /// <summary>
    /// The hidden units of the small networks that rebuild each concept, and each label, from its causes. Default: 32.
    /// </summary>
    public int MaskUnits { get; set; } = 32;

    /// <summary>The weight that pulls the encoder's output towards a standard normal distribution. Default: 0.3.</summary>
    public double LatentPriorWeight { get; set; } = 0.3;

    /// <summary>The weight that pulls each concept towards its label. Default: 1.</summary>
    public double ConceptPriorWeight { get; set; } = 1;

    /// <summary>The variance of the noise added to the concepts during training. Default: 0.001.</summary>
    public double LatentVariance { get; set; } = 0.001;

    /// <summary>The weight of the penalty on cycles in the graph. Default: 3.</summary>
    public double CyclePenalty { get; set; } = 3;

    /// <summary>The weight of the square of the penalty on cycles in the graph. Default: 0.5.</summary>
    public double SquaredCyclePenalty { get; set; } = 0.5;

    /// <summary>
    /// The graph matrix before training, [cause, effect]. Default: null (all zero).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The authors' program starts from the known order of their four concepts, with ones from each of the first two concepts
    /// to every later one. Without such knowledge the labels alone must give the directions, which they do only when an effect
    /// has several causes.
    /// </para>
    /// </remarks>
    public double[,]? InitialGraph { get; set; }

    /// <summary>
    /// The value of each concept's label that counts as zero. Default: null (the mean of the labels seen in training).
    /// </summary>
    /// <remarks>
    /// <para>The authors have fixed numbers for each of their data sets: 0, 100, 6.5 and 10 for the pendulum.</para>
    /// </remarks>
    public double[]? LabelCentres { get; set; }

    /// <summary>
    /// The size of one unit of each concept's label. Default: null (the standard deviation of the labels seen in training).
    /// </summary>
    /// <remarks>
    /// <para>The authors have fixed numbers for each of their data sets: 44, 40, 3.5 and 5 for the pendulum.</para>
    /// </remarks>
    public double[]? LabelScales { get; set; }

    /// <summary>Throws when a setting makes no sense for the given number of concepts.</summary>
    internal void Validate(int concepts)
    {
        Require(ConceptSize, nameof(ConceptSize));
        Require(MaskUnits, nameof(MaskUnits));
        foreach (var (units, name) in new[] { (EncoderUnits, nameof(EncoderUnits)), (DecoderUnits, nameof(DecoderUnits)) })
        {
            if (units is null) throw new ArgumentException($"{name} must not be null.", OptionsParameterName);
            foreach (int count in units) Require(count, name);
        }

        RequireNonNegative(LatentPriorWeight, nameof(LatentPriorWeight));
        RequireNonNegative(ConceptPriorWeight, nameof(ConceptPriorWeight));
        RequireNonNegative(LatentVariance, nameof(LatentVariance));
        RequireNonNegative(CyclePenalty, nameof(CyclePenalty));
        RequireNonNegative(SquaredCyclePenalty, nameof(SquaredCyclePenalty));
        RequirePerConcept(LabelCentres, nameof(LabelCentres), concepts);
        RequirePerConcept(LabelScales, nameof(LabelScales), concepts);
        foreach (double scale in LabelScales ?? Array.Empty<double>()) Require(scale, nameof(LabelScales));
        if (InitialGraph is null) return;
        if (InitialGraph.GetLength(0) != concepts || InitialGraph.GetLength(1) != concepts)
        {
            throw new ArgumentException(
                $"InitialGraph is {InitialGraph.GetLength(0)} x {InitialGraph.GetLength(1)}, but there are {concepts} concepts.",
                OptionsParameterName);
        }

        foreach (double weight in InitialGraph)
        {
            if (double.IsNaN(weight) || double.IsInfinity(weight))
                throw new ArgumentException("InitialGraph must have only finite values.", OptionsParameterName);
        }
    }

    private static void RequirePerConcept(double[]? values, string name, int concepts)
    {
        if (values is null) return;
        if (values.Length != concepts)
            throw new ArgumentException($"{name} has {values.Length} values, but there are {concepts} concepts.", OptionsParameterName);
        if (values.Any(value => double.IsNaN(value) || double.IsInfinity(value)))
            throw new ArgumentException($"{name} must have only finite values.", OptionsParameterName);
    }
}
