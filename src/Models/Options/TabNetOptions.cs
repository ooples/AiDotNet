using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of TabNet, a network for tables that picks a few columns in each of several steps.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Arik and Pfister 2021, "TabNet: Attentive Interpretable Tabular Learning". The defaults are those of the paper's
/// Forest Cover Type experiment, which the authors' code runs. They train it with batches of 16,384 rows.
/// </para>
/// <para>
/// <b>For Beginners:</b> The defaults suit large tables. For a few thousand rows, try 8 or 16 for <see cref="FeatureDimension"/>
/// and <see cref="OutputDimension"/> and 128 for <see cref="VirtualBatchSize"/>.
/// </para>
/// </remarks>
public class TabNetOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with the paper's defaults.</summary>
    public TabNetOptions()
    {
        // The authors' code only cuts single gradient values at 2000, which never matters in practice.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public TabNetOptions(TabNetOptions<T> other) : base(other)
    {
        NumDecisionSteps = other.NumDecisionSteps;
        FeatureDimension = other.FeatureDimension;
        OutputDimension = other.OutputDimension;
        RelaxationFactor = other.RelaxationFactor;
        SparsityCoefficient = other.SparsityCoefficient;
        NumSharedLayers = other.NumSharedLayers;
        NumStepSpecificLayers = other.NumStepSpecificLayers;
        MaskFunction = other.MaskFunction;
        ColumnGroups = other.ColumnGroups?.ToArray();
        CategoricalEmbeddingDimensions = other.CategoricalEmbeddingDimensions?.ToArray();
        VirtualBatchSize = other.VirtualBatchSize;
        BatchNormalizationMomentum = other.BatchNormalizationMomentum;
        DropoutRate = other.DropoutRate;
        UseOutputBias = other.UseOutputBias;
        Epsilon = other.Epsilon;
        LearningRate = other.LearningRate;
        LearningRateDecayRate = other.LearningRateDecayRate;
        LearningRateDecaySteps = other.LearningRateDecaySteps;
        PretrainingEpochs = other.PretrainingEpochs;
        PretrainingBatchSize = other.PretrainingBatchSize;
        PretrainingMaskingRate = other.PretrainingMaskingRate;
        PretrainingNumSharedLayers = other.PretrainingNumSharedLayers;
        PretrainingNumStepSpecificLayers = other.PretrainingNumStepSpecificLayers;
    }

    /// <summary>Gets or sets the number of steps. Each step picks columns and adds a decision.</summary>
    /// <value>Defaults to 5. The paper finds 3 to 10 best for most tables.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Think of a person who looks at a few columns, forms an opinion, and then looks at a few
    /// others. This is how often the network does that.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(5, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public int NumDecisionSteps { get; set; } = 5;

    /// <summary>
    /// Gets or sets the width of what a step passes on to choose the next step's columns, N_a in the paper.
    /// </summary>
    /// <value>Defaults to 64. The paper keeps it equal to <see cref="OutputDimension"/>.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many numbers a step passes on to help choose the next columns. Change it together
    /// with the width of the decision.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(64, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public int FeatureDimension { get; set; } = 64;

    /// <summary>Gets or sets the width of a step's decision, N_d in the paper.</summary>
    /// <value>Defaults to 64.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many numbers a step uses to state its opinion. More can express finer differences,
    /// but small tables are memorized more easily.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(64, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public int OutputDimension { get; set; } = 64;

    /// <summary>Gets or sets how freely a column can be used again in a later step, gamma in the paper.</summary>
    /// <value>Defaults to 1.5. 1 allows each column in only one step; larger values allow more reuse.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> At 1, a column that was used once is used up. Raise it if a few columns matter much more
    /// than all others and the network should come back to them.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1.5, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public double RelaxationFactor { get; set; } = 1.5;

    /// <summary>
    /// Gets or sets the weight of the loss that makes the network use few columns per step, lambda_sparse in the paper.
    /// </summary>
    /// <value>Defaults to 0.0001. 0 turns it off.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A larger value makes each step look at fewer columns, which makes predictions easier to
    /// explain. Too large a value makes them worse.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1e-4, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public double SparsityCoefficient { get; set; } = 1e-4;

    /// <summary>Gets or sets the number of layers in a feature transformer that all steps share.</summary>
    /// <value>Defaults to 2.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> What these layers learn is used by every step, which saves weights and works well with
    /// little data.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(2, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public int NumSharedLayers { get; set; } = 2;

    /// <summary>Gets or sets the number of layers in a feature transformer that each step has for itself.</summary>
    /// <value>Defaults to 2.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These layers let each step treat its columns in its own way. More of them mean more
    /// weights to learn.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(2, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public int NumStepSpecificLayers { get; set; } = 2;

    /// <summary>Gets or sets how a step turns scores into shares of attention.</summary>
    /// <value>Defaults to sparsemax, the paper's choice.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A step gives every column a share of its attention. Sparsemax sets the share of
    /// unimportant columns to exactly 0; entmax does so less strictly.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabNetMaskFunction.Sparsemax, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public TabNetMaskFunction MaskFunction { get; set; } = TabNetMaskFunction.Sparsemax;

    /// <summary>
    /// Gets or sets groups of columns that a step uses together or not at all, such as the columns of one one-hot encoding.
    /// </summary>
    /// <value>
    /// One group number per column of the table; columns with the same number share a mask value. Null, the default, treats
    /// every column on its own.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Suppose columns 1 to 3 describe one thing, such as a date split into parts. Give them
    /// the same group number and the network uses or skips them together.
    /// </para>
    /// </remarks>
    public int[]? ColumnGroups { get; set; }

    /// <summary>Gets or sets the length of the vector that stands for a category, for each categorical column.</summary>
    /// <value>
    /// One length per entry of <see cref="TabularNetworkOptions.CategoricalCardinalities"/>. Null, the default, means 1 for
    /// all, as in the paper.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Give one length per categorical column, in the order of the category counts. A length of
    /// 3 describes every category of that column with three learned numbers.
    /// </para>
    /// </remarks>
    public int[]? CategoricalEmbeddingDimensions { get; set; }

    /// <summary>
    /// Gets or sets the number of rows that batch norm normalizes together during training (ghost batch norm).
    /// </summary>
    /// <value>
    /// Defaults to 512. 0 normalizes the whole batch at once. A batch that is no multiple is split into about equal parts
    /// of at most this size.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Batch norm compares the rows of a batch. In a very large batch it is computed for
    /// smaller parts of this size, which often helps with new rows.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(512, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public int VirtualBatchSize { get; set; } = 512;

    /// <summary>Gets or sets the weight of a new batch in the averages that batch norm uses for predictions.</summary>
    /// <value>Defaults to 0.3. The paper writes this as m_B = 0.7, the weight of the old average.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> During training the network remembers the average of what it saw. A larger value forgets
    /// old batches faster.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.3, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public double BatchNormalizationMomentum { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the share of the summed decisions that is dropped during training, before the output layer.
    /// </summary>
    /// <value>Defaults to 0, because the paper has no dropout.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dropout ignores a random share of the numbers during training, so the network can't rely
    /// on a single one. Raise it if new rows are predicted much worse than the training rows.
    /// </para>
    /// </remarks>
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets whether the output layer adds a constant.</summary>
    /// <value>Null, the default, follows the authors' code: yes for regression, no for classification.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A constant helps when the answers are far from 0, such as prices. Leave it unset unless
    /// you compare with other code.
    /// </para>
    /// </remarks>
    public bool? UseOutputBias { get; set; }

    /// <summary>Gets or sets what is added to a mask value before its logarithm in the sparsity loss.</summary>
    /// <value>Defaults to 0.00001, as in the authors' code.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A tiny number that prevents the logarithm of 0. There is almost never a reason to change
    /// it.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1e-5, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public double Epsilon { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets the learning rate of Adam at the start. It applies when you give the network no optimizer.
    /// </summary>
    /// <value>Defaults to 0.02.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The size of the steps in which the network learns. If the loss jumps around, lower it.
    /// If the loss hardly falls, raise it.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.02, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public double LearningRate { get; set; } = 0.02;

    /// <summary>
    /// Gets or sets the factor by which the learning rate shrinks over <see cref="LearningRateDecaySteps"/> training steps.
    /// </summary>
    /// <value>Defaults to 0.95. 1 keeps the rate constant.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The steps get smaller as training goes on. With 0.95, they shrink to 95% of their size
    /// once per decay period.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.95, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public double LearningRateDecayRate { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets the number of training steps over which the learning rate shrinks by <see
    /// cref="LearningRateDecayRate"/>.
    /// </summary>
    /// <value>Defaults to 500. The rate falls a little with every step, as in the authors' code.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The number of training steps in one decay period. Use a smaller number if you train for
    /// only a few hundred steps.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(500, Source = "Arik and Pfister 2021, appendix: the Forest Cover Type experiment and its published code")]
    public int LearningRateDecaySteps { get; set; } = 500;

    /// <summary>Gets or sets how often pre-training goes through the rows.</summary>
    /// <value>Defaults to 100, as in the pytorch-tabnet package.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pre-training learns from rows without answers before the real training. One epoch is one
    /// pass over those rows.
    /// </para>
    /// </remarks>
    public int PretrainingEpochs { get; set; } = 100;

    /// <summary>Gets or sets the number of rows in a step of pre-training.</summary>
    /// <value>Defaults to 1024, as in the pytorch-tabnet package.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The network looks at this many rows before it changes its weights. More rows give
    /// steadier steps and need more memory.
    /// </para>
    /// </remarks>
    public int PretrainingBatchSize { get; set; } = 1024;

    /// <summary>Gets or sets the share of cells that pre-training hides and the network has to recover.</summary>
    /// <value>
    /// Defaults to 0.2, as in the pytorch-tabnet package; the paper gives no value. The columns of a group are hidden
    /// together.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With 0.2, two cells in ten are hidden and the network learns by guessing them from the
    /// others.
    /// </para>
    /// </remarks>
    public double PretrainingMaskingRate { get; set; } = 0.2;

    /// <summary>Gets or sets the number of layers that the steps of the pre-training decoder share.</summary>
    /// <value>Defaults to 1, as in the pytorch-tabnet package.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The decoder rebuilds the hidden cells and is thrown away afterwards. It can be small.
    /// </para>
    /// </remarks>
    public int PretrainingNumSharedLayers { get; set; } = 1;

    /// <summary>Gets or sets the number of layers that each step of the pre-training decoder has for itself.</summary>
    /// <value>Defaults to 1, as in the pytorch-tabnet package.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The decoder rebuilds the hidden cells and is thrown away afterwards. It can be small.
    /// </para>
    /// </remarks>
    public int PretrainingNumStepSpecificLayers { get; set; } = 1;

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        Require(NumDecisionSteps, nameof(NumDecisionSteps));
        Require(FeatureDimension, nameof(FeatureDimension));
        Require(OutputDimension, nameof(OutputDimension));
        if (!(RelaxationFactor >= 1)) throw new ArgumentException($"RelaxationFactor is {RelaxationFactor}, but it must be at least 1.");
        RequireNonNegative(SparsityCoefficient, nameof(SparsityCoefficient));
        RequireLayers(NumSharedLayers, NumStepSpecificLayers, nameof(NumSharedLayers), nameof(NumStepSpecificLayers));
        TabNetAttentiveEncoderLayer<T>.CheckGroups(ColumnGroups, columnCount);
        TabNetAttentiveEncoderLayer<T>.ResolveEmbeddingDimensions(CategoricalCardinalities, CategoricalEmbeddingDimensions);
        if (VirtualBatchSize < 0 || VirtualBatchSize == 1)
            throw new ArgumentException($"VirtualBatchSize is {VirtualBatchSize}, but a batch norm needs at least 2 rows. Use 0 for the whole batch.");
        if (!(BatchNormalizationMomentum > 0 && BatchNormalizationMomentum <= 1))
            throw new ArgumentException($"BatchNormalizationMomentum is {BatchNormalizationMomentum}, but it must be above 0 and at most 1.");
        RequireRate(DropoutRate, nameof(DropoutRate));
        Require(Epsilon, nameof(Epsilon));
        Require(LearningRate, nameof(LearningRate));
        if (!(LearningRateDecayRate > 0 && LearningRateDecayRate <= 1))
            throw new ArgumentException($"LearningRateDecayRate is {LearningRateDecayRate}, but it must be above 0 and at most 1.");
        Require(LearningRateDecaySteps, nameof(LearningRateDecaySteps));
        Require(PretrainingEpochs, nameof(PretrainingEpochs));
        Require(PretrainingBatchSize, nameof(PretrainingBatchSize));
        if (!(PretrainingMaskingRate > 0 && PretrainingMaskingRate < 1))
            throw new ArgumentException($"PretrainingMaskingRate is {PretrainingMaskingRate}, but it must be above 0 and below 1.");
        RequireLayers(PretrainingNumSharedLayers, PretrainingNumStepSpecificLayers,
            nameof(PretrainingNumSharedLayers), nameof(PretrainingNumStepSpecificLayers));
    }

    private static void RequireLayers(int shared, int own, string sharedName, string ownName)
    {
        if (shared < 0) throw new ArgumentException($"{sharedName} is {shared}, but it can't be negative.");
        if (own < 0) throw new ArgumentException($"{ownName} is {own}, but it can't be negative.");
        if (shared + own == 0) throw new ArgumentException($"{sharedName} and {ownName} are both 0, but a feature transformer needs a layer.");
    }

    /// <summary>The learning rate schedule, which counts training steps.</summary>
    internal LearningRateSchedulers.ExponentialLRScheduler CreateSchedule()
        => new(LearningRate, Math.Pow(LearningRateDecayRate, 1.0 / LearningRateDecaySteps));

    /// <summary>Copies these settings.</summary>
    /// <returns>A new instance with the same settings.</returns>
    public TabNetOptions<T> Clone() => new(this);
}
