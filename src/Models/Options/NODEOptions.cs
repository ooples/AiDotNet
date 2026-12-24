using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of NODE, an ensemble of decision trees that is trained like a neural network.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Popov, Morozov and Babenko 2019, "Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data". The
/// defaults are the paper's default architecture, one layer of 2048 trees of depth six, and the settings of the authors' code.
/// They train with batches of 1024 rows and stop when the validation error no longer falls.
/// </para>
/// <para>
/// <b>For Beginners:</b> The defaults work for most tables when the columns have a similar scale; the authors transform every
/// column to a normal distribution first (<c>QuantileTransformer</c>). For more accuracy try <see cref="NumLayers"/> from 2 to 8
/// with the same total number of trees.
/// </para>
/// </remarks>
public class NODEOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with the paper's defaults.</summary>
    public NODEOptions()
    {
        // The authors train without gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public NODEOptions(NODEOptions<T> other) : base(other)
    {
        CategoricalEmbeddingDimensions = other.CategoricalEmbeddingDimensions?.ToArray();
        NumLayers = other.NumLayers;
        NumTrees = other.NumTrees;
        TreeDepth = other.TreeDepth;
        TreeOutputDimension = other.TreeOutputDimension;
        MaxFeatures = other.MaxFeatures;
        InputDropoutRate = other.InputDropoutRate;
        ChoiceFunction = other.ChoiceFunction;
        ThresholdInitBeta = other.ThresholdInitBeta;
        ThresholdInitCutoff = other.ThresholdInitCutoff;
        LearningRate = other.LearningRate;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        Nu1 = other.Nu1;
        Nu2 = other.Nu2;
        CheckpointInterval = other.CheckpointInterval;
        AveragedCheckpoints = other.AveragedCheckpoints;
    }

    /// <summary>Gets or sets the length of the vector each categorical column becomes.</summary>
    /// <value>
    /// One length per categorical column, or null (the default) for half its number of categories rounded up, at most 50. The
    /// authors replace categories by the average target of their rows before training instead.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Give one length per categorical column, in the order of the category counts. A length of
    /// 3 describes every category of that column with three learned numbers.
    /// </para>
    /// </remarks>
    public int[]? CategoricalEmbeddingDimensions { get; set; }

    /// <summary>Gets or sets the number of tree layers. Each also sees what the layers before it returned.</summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With several layers, later trees build on the answers of earlier ones. One layer is a
    /// good start.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public int NumLayers { get; set; } = 1;

    /// <summary>Gets or sets the number of trees of each layer.</summary>
    /// <value>Defaults to 2048.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The prediction is the average over many trees. More trees give steadier predictions and
    /// need more time and memory.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(2048, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public int NumTrees { get; set; } = 2048;

    /// <summary>Gets or sets the number of splits of a tree, which has 2^depth leaves.</summary>
    /// <value>Defaults to 6.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A tree asks this many yes-or-no questions about a row. Each extra question doubles the
    /// number of leaves.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(6, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public int TreeDepth { get; set; } = 6;

    /// <summary>
    /// Gets or sets the number of values of a leaf. The first ones are averaged into the prediction, one per output; the next
    /// layer uses all of them.
    /// </summary>
    /// <value>
    /// Defaults to null, the authors' choice: two more than the outputs for regression or a single output, one more otherwise.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many numbers each leaf holds. Leave it unset to hold just what the prediction needs.
    /// </para>
    /// </remarks>
    public int? TreeOutputDimension { get; set; }

    /// <summary>
    /// Gets or sets the most features a layer sees: the table's own, and the newest outputs of the layers before it.
    /// </summary>
    /// <value>Defaults to null, no limit. It has no effect with a single layer.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With many layers, the later ones see the table and everything before them. This limit
    /// saves memory by dropping the oldest results.
    /// </para>
    /// </remarks>
    public int? MaxFeatures { get; set; }

    /// <summary>Gets or sets the dropout on the features of every layer.</summary>
    /// <value>Defaults to 0.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dropout hides a random share of the features during training, so the trees can't rely on
    /// a single one. 0 switches it off.
    /// </para>
    /// </remarks>
    public double InputDropoutRate { get; set; }

    /// <summary>Gets or sets what picks the feature and the side of a split.</summary>
    /// <value>Defaults to <see cref="ObliviousTreeChoiceFunction.Entmax15"/>, as in the paper.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A tree has to pick one column for each question. Sharper choices ignore most columns
    /// completely; softmax always mixes all of them a little.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(ObliviousTreeChoiceFunction.Entmax15, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public ObliviousTreeChoiceFunction ChoiceFunction { get; set; } = ObliviousTreeChoiceFunction.Entmax15;

    /// <summary>
    /// Gets or sets where the split points start: at percentiles of the data drawn from a beta distribution with this value for
    /// both parameters. Above 1 they gather around the median, below 1 at the extremes.
    /// </summary>
    /// <value>Defaults to 1, every percentile equally likely.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The first split points are values from your data. At 1 any value is as likely as
    /// another; larger numbers prefer values in the middle.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public double ThresholdInitBeta { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the share of the rows that start on both sides of a split at once. Above 1 all do, and by a margin.
    /// </summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A soft split sends a row partly to both sides. Larger values start with softer splits,
    /// smaller ones with sharper splits.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public double ThresholdInitCutoff { get; set; } = 1.0;

    /// <summary>Gets or sets the learning rate of the default optimizer, quasi-hyperbolic Adam.</summary>
    /// <value>Defaults to 0.001.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The size of the steps in which the network learns. If the loss jumps around, lower it.
    /// If the loss hardly falls, raise it.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1e-3, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets how much of the average gradient the default optimizer keeps in each step.</summary>
    /// <value>Defaults to 0.95.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The optimizer smooths its steps by remembering earlier ones. Values near 1 remember
    /// longer.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.95, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public double Beta1 { get; set; } = 0.95;

    /// <summary>Gets or sets how much of the average squared gradient the default optimizer keeps in each step.</summary>
    /// <value>Defaults to 0.998.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The optimizer remembers how large the gradients were, to choose a fitting step for each
    /// weight. Values near 1 remember longer.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.998, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public double Beta2 { get; set; } = 0.998;

    /// <summary>
    /// Gets or sets the weight of the average gradient in the default optimizer's step; the rest is the current gradient.
    /// </summary>
    /// <value>Defaults to 0.7. With 1 for both, the optimizer is Adam.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This mixes the newest gradient with the remembered average. At 0 only the newest counts,
    /// at 1 only the average.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.7, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public double Nu1 { get; set; } = 0.7;

    /// <summary>
    /// Gets or sets the weight of the average squared gradient in the default optimizer's step; the rest is the current one.
    /// </summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This mixes the newest squared gradient with the remembered average. At 1 only the
    /// average counts, as in Adam.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public double Nu2 { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets after how many training steps the network keeps a copy of its weights for <c>AverageCheckpoints()</c>.
    /// </summary>
    /// <value>Defaults to 100, as in the authors' notebooks. 0 keeps none.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The network keeps a copy of its weights every so many steps. The average of the last
    /// copies often predicts better than the final weights.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(100, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public int CheckpointInterval { get; set; } = 100;

    /// <summary>Gets or sets how many of the last copies <c>AverageCheckpoints()</c> averages.</summary>
    /// <value>Defaults to 5.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> More copies give a smoother average and need more memory: each copy is as large as the
    /// network.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(5, Source = "Popov et al. 2019, Sec. 4.1 (one layer of 2048 trees of depth six) and the authors' notebooks")]
    public int AveragedCheckpoints { get; set; } = 5;

    /// <summary>The number of values of a leaf for a network with this many outputs.</summary>
    internal int ResolveTreeOutputDimension(int outputs, bool regression)
        => TreeOutputDimension ?? checked(outputs + (regression || outputs == 1 ? 2 : 1));

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        int features = columnCount - (CategoricalCardinalities?.Length ?? 0)
            + TabularFeatureEncoderLayer<T>.ResolveEmbeddingDimensions(CategoricalCardinalities, CategoricalEmbeddingDimensions).Sum();
        Require(NumLayers, nameof(NumLayers));
        Require(NumTrees, nameof(NumTrees));
        Require(TreeDepth, nameof(TreeDepth));
        if (TreeDepth > 20) throw new ArgumentException($"TreeDepth is {TreeDepth}, but a tree can have at most 20 levels.");
        if (TreeOutputDimension is int values) Require(values, nameof(TreeOutputDimension));
        if (MaxFeatures is int limit && limit < features)
            throw new ArgumentException($"MaxFeatures is {limit}, but the table alone has {features} features.");
        RequireRate(InputDropoutRate, nameof(InputDropoutRate));
        if (!Enum.IsDefined(typeof(ObliviousTreeChoiceFunction), ChoiceFunction))
            throw new ArgumentException($"{ChoiceFunction} is not a known choice function.");
        Require(ThresholdInitBeta, nameof(ThresholdInitBeta));
        Require(ThresholdInitCutoff, nameof(ThresholdInitCutoff));
        Require(LearningRate, nameof(LearningRate));
        RequireRate(Beta1, nameof(Beta1));
        RequireRate(Beta2, nameof(Beta2));
        RequireShare(Nu1, nameof(Nu1));
        RequireShare(Nu2, nameof(Nu2));
        RequireNonNegative(CheckpointInterval, nameof(CheckpointInterval));
        Require(AveragedCheckpoints, nameof(AveragedCheckpoints));
    }

    private static void RequireShare(double value, string name)
    {
        if (!(value >= 0 && value <= 1)) throw new ArgumentException($"{name} is {value}, but it must be from 0 to 1.");
    }

    /// <summary>Creates a copy of the settings.</summary>
    /// <returns>A new instance with the same values.</returns>
    public NODEOptions<T> Clone() => new(this);
}
