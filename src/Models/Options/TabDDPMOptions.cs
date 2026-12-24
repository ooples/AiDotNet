using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of <see cref="AiDotNet.NeuralNetworks.SyntheticData.TabDDPMGenerator{T}"/>, which writes new table rows by removing
/// noise step by step.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Kotelnikov et al. 2023, "TabDDPM: Modelling Tabular Data with Diffusion Models". The paper searches the network and the
/// training length for each table; the defaults here are the starting configuration the authors ship for their tables
/// (<c>exp/*/config.toml</c>): two hidden layers of 256, 1000 noise steps with the cosine schedule, 1000 training steps on
/// batches of 4096 rows, AdamW with a learning rate of 0.001 and a weight decay of 0.00001. Their searches go up to 30000
/// training steps, so raise <see cref="TrainingSteps"/> first when the rows aren't good enough.
/// </para>
/// <para>
/// In a numeric column with at most 32 different values, all whole numbers, new rows repeat the table's own values, as in the
/// authors' code. No setting changes that.
/// </para>
/// <para>
/// <b>For Beginners:</b> The defaults are a quick start. Rows get better with more training steps and, for a large table, wider
/// layers.
/// <code>
/// var options = new TabDDPMOptions&lt;double&gt; { TrainingSteps = 20000, TargetColumn = 4 };
/// var generator = new TabDDPMGenerator&lt;double&gt;(architecture, options);
/// </code>
/// </para>
/// </remarks>
public class TabDDPMOptions<T> : SyntheticDataGeneratorOptions<T>
{
    /// <summary>Creates the authors' starting configuration.</summary>
    public TabDDPMOptions()
    {
        // The authors' training clips no gradients.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public TabDDPMOptions(TabDDPMOptions<T> other) : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Process = other.Process;
        TargetColumn = other.TargetColumn;
        MLPDimensions = (int[])other.MLPDimensions.Clone();
        TimestepEmbeddingDimension = other.TimestepEmbeddingDimension;
        DropoutRate = other.DropoutRate;
        NumTimesteps = other.NumTimesteps;
        BetaSchedule = other.BetaSchedule;
        BetaStart = other.BetaStart;
        BetaEnd = other.BetaEnd;
        TrainingSteps = other.TrainingSteps;
        BatchSize = other.BatchSize;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
    }

    /// <summary>How noise becomes a row.</summary>
    /// <value>The paper's diffusion by default.</value>
    public TabularGenerationProcess Process { get; set; } = TabularGenerationProcess.Diffusion;

    /// <summary>
    /// The number of the categorical column that steers the others, counted from 0, or null to treat all columns alike.
    /// </summary>
    /// <value>Null by default.</value>
    /// <remarks>
    /// <para>
    /// The paper gives the network the class of a classification table: it learns the other columns for each class, and a new
    /// row first draws its class as often as the table holds it. This also lets <c>Generate</c> write rows of a chosen class.
    /// A numeric target needs no setting: as in the paper it is one more numeric column.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> If your table has a column you want to predict later, such as "will leave: yes or no", name it here.
    /// </para>
    /// </remarks>
    public int? TargetColumn { get; set; }

    /// <summary>The widths of the network's hidden layers.</summary>
    /// <value>256 and 256 by default.</value>
    public int[] MLPDimensions { get; set; } = [256, 256];

    /// <summary>The length of the vector that tells the network the time, and of the vector a row becomes first.</summary>
    /// <value>128 by default.</value>
    public int TimestepEmbeddingDimension { get; set; } = 128;

    /// <summary>The share of values switched off after each hidden layer during training.</summary>
    /// <value>0 by default.</value>
    public double DropoutRate { get; set; }

    /// <summary>The number of noise steps, for numbers and categories alike. The flow doesn't use it.</summary>
    /// <value>1000 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Writing a row takes this many passes through the network, so fewer steps are faster but coarser.
    /// </para>
    /// </remarks>
    public int NumTimesteps { get; set; } = 1000;

    /// <summary>How the noise grows from step to step: the cosine schedule, or a straight line. The flow doesn't use it.</summary>
    /// <value><see cref="Enums.BetaSchedule.SquaredCosine"/> by default.</value>
    public BetaSchedule BetaSchedule { get; set; } = BetaSchedule.SquaredCosine;

    /// <summary>The noise of the first step of the linear schedule, for 1000 steps.</summary>
    /// <value>0.0001 by default. With another number of steps it is scaled by 1000 / steps, as the authors do.</value>
    public double BetaStart { get; set; } = 1e-4;

    /// <summary>The noise of the last step of the linear schedule, for 1000 steps.</summary>
    /// <value>0.02 by default. With another number of steps it is scaled by 1000 / steps, as the authors do.</value>
    public double BetaEnd { get; set; } = 0.02;

    /// <summary>The number of training steps, one batch each, of a fit that names no number of epochs.</summary>
    /// <value>1000 by default.</value>
    public int TrainingSteps { get; set; } = 1000;

    /// <summary>The number of rows of a training step, and of the rows written at once.</summary>
    /// <value>4096 by default; a smaller table is one batch.</value>
    public int BatchSize { get; set; } = 4096;

    /// <summary>The learning rate of the first step; it falls in a straight line to 0 at the end of the training.</summary>
    /// <value>0.001 by default.</value>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>How strongly AdamW pulls every weight towards zero.</summary>
    /// <value>0.00001 by default.</value>
    public double WeightDecay { get; set; } = 1e-5;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting has a value the generator can't work with.</exception>
    public void Validate()
    {
        if (!Enum.IsDefined(typeof(TabularGenerationProcess), Process))
            throw new ArgumentException($"{nameof(Process)} has the unknown value {(int)Process}.", nameof(Process));
        if (BetaSchedule != BetaSchedule.SquaredCosine && BetaSchedule != BetaSchedule.Linear)
            throw new ArgumentException(
                $"{nameof(BetaSchedule)} is {BetaSchedule}; TabDDPM has the schedules SquaredCosine and Linear.", nameof(BetaSchedule));
        if (TargetColumn < 0)
            throw new ArgumentException($"{nameof(TargetColumn)} is {TargetColumn}; columns are counted from 0.", nameof(TargetColumn));
        if (MLPDimensions is null || MLPDimensions.Length == 0 || Array.Exists(MLPDimensions, width => width <= 0))
            throw new ArgumentException($"{nameof(MLPDimensions)} needs at least one width, each above 0.", nameof(MLPDimensions));
        RequirePositive(TimestepEmbeddingDimension, nameof(TimestepEmbeddingDimension), 2);
        RequirePositive(NumTimesteps, nameof(NumTimesteps), 2);
        RequirePositive(TrainingSteps, nameof(TrainingSteps), 1);
        RequirePositive(BatchSize, nameof(BatchSize), 1);
        if (!(DropoutRate >= 0 && DropoutRate < 1))
            throw new ArgumentException($"{nameof(DropoutRate)} is {DropoutRate}; it must be at least 0 and below 1.", nameof(DropoutRate));
        if (!(LearningRate > 0) || double.IsInfinity(LearningRate))
            throw new ArgumentException($"{nameof(LearningRate)} is {LearningRate}; it must be above 0.", nameof(LearningRate));
        if (!(WeightDecay >= 0) || double.IsInfinity(WeightDecay))
            throw new ArgumentException($"{nameof(WeightDecay)} is {WeightDecay}; it must be 0 or more.", nameof(WeightDecay));
        double scale = 1000.0 / NumTimesteps;
        if (BetaSchedule == BetaSchedule.Linear && !(BetaStart > 0 && BetaEnd >= BetaStart && scale * BetaEnd < 1))
            throw new ArgumentException(
                $"The linear schedule needs 0 < {nameof(BetaStart)} <= {nameof(BetaEnd)} and 1000 / {nameof(NumTimesteps)} * "
                + $"{nameof(BetaEnd)} below 1; they are {BetaStart}, {BetaEnd} and {scale * BetaEnd}.", nameof(BetaEnd));
    }

    private static void RequirePositive(int value, string name, int minimum)
    {
        if (value < minimum) throw new ArgumentException($"{name} is {value}; it must be at least {minimum}.", name);
    }
}
