using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TabR, a retrieval-augmented model for tabular data.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// TabR combines neural networks with instance-based learning by retrieving similar
/// training examples and using their information to help make predictions. It encodes
/// both the query sample and retrieved neighbors, then aggregates the information
/// using attention.
/// </para>
/// <para>
/// <b>For Beginners:</b> TabR is like a student who looks at similar past problems
/// to help solve a new one.
///
/// How it works:
/// 1. **Encode**: Convert features to a learned representation
/// 2. **Retrieve**: Find the K most similar training samples
/// 3. **Attend**: Use attention to aggregate information from neighbors
/// 4. **Predict**: Make a prediction using both query and neighbor information
///
/// Why this works well for tabular data:
/// - Tabular data often has local structure (similar inputs → similar outputs)
/// - Retrieval adds "memory" without needing to memorize in network weights
/// - Combines strengths of neural networks (feature learning) and k-NN (locality)
/// - Naturally handles rare patterns by finding similar examples
///
/// Example usage:
/// <code>
/// var options = new TabROptions&lt;double&gt;
/// {
///     NumNeighbors = 96,
///     EmbeddingDimension = 265,
///     EncoderNumBlocks = 0,
///     PredictorNumBlocks = 1
/// };
/// var model = new TabRNetwork&lt;double&gt;(architecture, options);
/// </code>
/// </para>
/// <para>
/// Reference: "TabR: Tabular Deep Learning Meets Nearest Neighbors" (2023)
/// </para>
/// </remarks>
public class TabROptions<T> : TabularNetworkOptions
{
    /// <summary>Creates the settings of the paper's default model, TabR-S.</summary>
    public TabROptions()
    {
        // The authors train without gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    public TabROptions(TabROptions<T> other) : base(other)
    {
        BinaryColumns = other.BinaryColumns?.ToArray();
        NumNeighbors = other.NumNeighbors;
        EmbeddingDimension = other.EmbeddingDimension;
        BlockWidthMultiplier = other.BlockWidthMultiplier;
        EncoderNumBlocks = other.EncoderNumBlocks;
        PredictorNumBlocks = other.PredictorNumBlocks;
        MixerNormalization = other.MixerNormalization;
        Normalization = other.Normalization;
        Activation = other.Activation;
        NumericEmbedding = other.NumericEmbedding;
        NumFrequencies = other.NumFrequencies;
        FrequencyInitScale = other.FrequencyInitScale;
        NumericEmbeddingDimension = other.NumericEmbeddingDimension;
        LiteNumericEmbedding = other.LiteNumericEmbedding;
        DropoutRate = other.DropoutRate;
        BlockOutputDropoutRate = other.BlockOutputDropoutRate;
        ContextDropoutRate = other.ContextDropoutRate;
        ValueOutputBiasMode = other.ValueOutputBiasMode;
        IncludeNeighborTargets = other.IncludeNeighborTargets;
        RetrievalTemperature = other.RetrievalTemperature;
        NormalizeEmbeddings = other.NormalizeEmbeddings;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MemoryEfficient = other.MemoryEfficient;
        CandidateBatchSize = other.CandidateBatchSize;
    }

    /// <summary>
    /// Gets or sets the indexes of number columns that hold only two values, such as yes/no as 1/0.
    /// </summary>
    /// <value>Null by default: none.</value>
    /// <remarks>
    /// A <see cref="NumericEmbedding"/> skips these columns, as in the authors' code. Without a numeric embedding the setting only
    /// changes the order of the columns inside the network.
    /// <para>
    /// <b>For Beginners:</b> List the columns that only hold 0 or 1. They are used as they are, because there is
    /// nothing between 0 and 1 to describe more finely.
    /// </para>
    /// </remarks>
    public int[]? BinaryColumns { get; set; }

    /// <summary>
    /// Gets or sets the number of nearest neighbors to retrieve.
    /// </summary>
    /// <value>The number of neighbors, defaulting to 96.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is how many similar training examples to look at:
    /// - Fewer neighbors (32-64): Faster, but might miss relevant examples
    /// - More neighbors (96-128): More context, but slower and might include less relevant samples
    ///
    /// The default of 96 works well for most datasets. Increase for larger datasets.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(96, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public int NumNeighbors { get; set; } = 96;

    /// <summary>
    /// Gets or sets the width of every hidden representation: the reference implementation's <c>d_main</c>.
    /// </summary>
    /// <value>265 by default, the paper's default TabR-S configuration.</value>
    /// <remarks>
    /// <para>
    /// The encoder's first linear map, every block's input and output, the keys, the values and the prediction
    /// head all have this width. Gorishniy et al. (2023) list <c>d = 265</c> among the default TabR-S
    /// hyperparameters. Must be positive.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This controls the size of the learned representation:
    /// - Smaller (128-192): Faster, good for smaller datasets
    /// - Larger (256-384): More capacity, better for complex relationships
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(265, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public int EmbeddingDimension { get; set; } = 265;

    /// <summary>
    /// Gets or sets the hidden width of every block and of the value MLP <c>T</c> as a multiple of
    /// <see cref="EmbeddingDimension"/>: the reference implementation's <c>d_multiplier</c>.
    /// </summary>
    /// <value>2.0 by default: the paper's first linear layer of the FFN and of T has output size 2d.</value>
    /// <remarks>
    /// The reference sets <c>d_block = int(d_main * d_multiplier)</c>, truncating, and each block maps
    /// <c>d_main -&gt; d_block -&gt; d_main</c>. Must be positive and give a block width of at least 1.
    /// <para>
    /// <b>For Beginners:</b> The hidden layer of each block is this many times as wide as the vector of a row. Wider
    /// blocks learn more and take longer.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(2.0, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public double BlockWidthMultiplier { get; set; } = 2.0;

    /// <summary>
    /// Gets or sets the number of residual blocks after the encoder's first linear map: the reference
    /// implementation's <c>encoder_n_blocks</c>.
    /// </summary>
    /// <value>0 by default, the paper's TabR-S configuration, whose encoder is the single linear map.</value>
    /// <remarks>
    /// Each block is <c>x + Dropout(dropout1)(Linear(Dropout(dropout0)(Activation(Linear(Norm(x))))))</c>, the norm
    /// skipped on the first encoder block. Must not be negative.
    /// <para>
    /// <b>For Beginners:</b> These blocks prepare a row before the search for similar rows. With 0, a single layer
    /// does it, which is fast and works well.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public int EncoderNumBlocks { get; set; } = 0;

    /// <summary>
    /// Gets or sets the number of residual blocks between the retrieval module and the prediction head: the
    /// reference implementation's <c>predictor_n_blocks</c>.
    /// </summary>
    /// <value>1 by default, the paper's TabR-S configuration.</value>
    /// <remarks>
    /// Every predictor block normalizes its input first. The head after them is
    /// <c>Linear(Activation(Norm(x)))</c>. Must not be negative.
    /// <para>
    /// <b>For Beginners:</b> These blocks turn the row and what its neighbors say into the prediction.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public int PredictorNumBlocks { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether the encoder output is normalized before the key projection <c>K</c>: the reference
    /// implementation's <c>mixer_normalization</c>.
    /// </summary>
    /// <value>Null by default, the reference's <c>'auto'</c>: on exactly when <see cref="EncoderNumBlocks"/> is positive.</value>
    /// <remarks>
    /// Only the key sees the normalized encoding; the representation the retrieved context is added to stays
    /// unnormalized. The reference asserts that an encoder without blocks has no mixer normalization, so true with
    /// <see cref="EncoderNumBlocks"/> = 0 is rejected.
    /// <para>
    /// <b>For Beginners:</b> This rescales the vectors of the rows before they are compared. Leave it at its default
    /// unless you compare variants.
    /// </para>
    /// </remarks>
    public bool? MixerNormalization { get; set; } = null;

    /// <summary>
    /// Gets or sets the normalization layer of the blocks, the mixer and the head: the reference implementation's
    /// <c>normalization</c>.
    /// </summary>
    /// <value><see cref="TabRNormalization.LayerNorm"/> by default, the paper's choice.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Normalizing keeps the numbers inside the network at a similar size, which makes training
    /// steadier.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabRNormalization.LayerNorm, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public TabRNormalization Normalization { get; set; } = TabRNormalization.LayerNorm;

    /// <summary>
    /// Gets or sets the activation inside every block, inside the value MLP <c>T</c> and in the head: the reference
    /// implementation's <c>activation</c>.
    /// </summary>
    /// <value><see cref="ActivationFunction.ReLU"/> by default, the paper's choice.</value>
    /// <remarks>
    /// Any element-wise activation; <see cref="ActivationFunction.Softmax"/> is rejected because it is not one.
    /// <para>
    /// <b>For Beginners:</b> The activation lets the network learn curves instead of straight lines only. Keep the
    /// default unless you compare variants.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(ActivationFunction.ReLU, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public ActivationFunction Activation { get; set; } = ActivationFunction.ReLU;

    /// <summary>
    /// Gets or sets how the numeric features are embedded before the encoder: the reference implementation's
    /// <c>num_embeddings</c>.
    /// </summary>
    /// <value><see cref="TabRNumericEmbedding.None"/> by default, the paper's TabR-S configuration.</value>
    /// <remarks>
    /// With <see cref="TabRNumericEmbedding.PeriodicLinearReLU"/> every feature becomes a
    /// <see cref="NumericEmbeddingDimension"/>-wide vector and the encoder's first linear map reads
    /// <c>features * d_embedding</c> inputs. Categorical and
    /// binary columns are left out.
    /// <para>
    /// <b>For Beginners:</b> A number can be used as it is, or be turned into several waves first. The waves help
    /// when small differences matter, such as between the ages 17 and 18.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabRNumericEmbedding.None, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public TabRNumericEmbedding NumericEmbedding { get; set; } = TabRNumericEmbedding.None;

    /// <summary>
    /// Gets or sets the number of learned frequencies per feature of the periodic embedding: the reference
    /// <c>n_frequencies</c>.
    /// </summary>
    /// <value>48 by default, the <c>rtdl_num_embeddings</c> default.</value>
    /// <remarks>
    /// <para>
    /// Read only with <see cref="TabRNumericEmbedding.PeriodicLinearReLU"/>. Must be positive.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each number is described by this many waves of different lengths. More waves can show
    /// finer differences.
    /// </para>
    /// </remarks>
    public int NumFrequencies { get; set; } = 48;

    /// <summary>
    /// Gets or sets the standard deviation of the initial frequencies of the periodic embedding: the reference
    /// <c>frequency_scale</c> (<c>frequency_init_scale</c> in <c>rtdl_num_embeddings</c>).
    /// </summary>
    /// <value>0.01 by default, the <c>rtdl_num_embeddings</c> default.</value>
    /// <remarks>
    /// The frequencies start as <c>N(0, scale^2)</c> draws. The scale matters: TabR tunes it log-uniformly in
    /// [0.01, 100]. Read only with <see cref="TabRNumericEmbedding.PeriodicLinearReLU"/>. Must be positive.
    /// <para>
    /// <b>For Beginners:</b> Larger values start with faster waves, which react to smaller differences in a number.
    /// This setting is worth tuning.
    /// </para>
    /// </remarks>
    public double FrequencyInitScale { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the width of each feature's embedding: the reference <c>d_embedding</c>.
    /// </summary>
    /// <value>24 by default, the <c>rtdl_num_embeddings</c> default.</value>
    /// <remarks>
    /// <para>
    /// Read only with <see cref="TabRNumericEmbedding.PeriodicLinearReLU"/>. Must be positive.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> How many numbers describe one numeric cell after the waves.
    /// </para>
    /// </remarks>
    public int NumericEmbeddingDimension { get; set; } = 24;

    /// <summary>
    /// Gets or sets whether the periodic embedding's linear map is shared by every feature: the reference <c>lite</c>.
    /// </summary>
    /// <value>True by default: every TabR configuration with PLR embeddings uses <c>lite = true</c>.</value>
    /// <remarks>
    /// False gives the original PLR embedding, one <c>Linear(2 n_frequencies, d_embedding)</c> per feature. Read only
    /// with <see cref="TabRNumericEmbedding.PeriodicLinearReLU"/>.
    /// <para>
    /// <b>For Beginners:</b> When on, all numeric columns share one layer, which saves weights. When off, each column
    /// learns its own.
    /// </para>
    /// </remarks>
    public bool LiteNumericEmbedding { get; set; } = true;

    /// <summary>
    /// Gets or sets the dropout rate after every hidden activation: the reference implementation's <c>dropout0</c>.
    /// </summary>
    /// <value>0.38852797479169876 by default, the paper's default TabR-S configuration.</value>
    /// <remarks>
    /// The reference <c>make_block</c> is <c>Linear -&gt; ReLU -&gt; Dropout(dropout0) -&gt; Linear -&gt; Dropout(dropout1)</c>,
    /// and the value MLP is <c>T = LinearWithoutBias(Dropout(dropout0)(ReLU(Linear(.))))</c>. This rate follows the
    /// activation of every encoder and predictor block and of T; <see cref="BlockOutputDropoutRate"/> is
    /// <c>dropout1</c>. It drops only inside training steps; prediction never drops. Must lie in [0, 1).
    /// <para>
    /// <b>For Beginners:</b> Dropout ignores a random share of the hidden numbers during training, so the network
    /// can't rely on a single one. Raise it if new rows are predicted much worse than the training rows.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.38852797479169876, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public double DropoutRate { get; set; } = 0.38852797479169876;

    /// <summary>
    /// Gets or sets the dropout rate on the output of every encoder and predictor block, before the residual add: the
    /// reference implementation's <c>dropout1</c>.
    /// </summary>
    /// <value>0 by default, the paper's TabR-S configuration.</value>
    /// <remarks>
    /// Drawn through the same training-step masks as <see cref="DropoutRate"/>: it drops only inside training steps,
    /// and prediction never drops. The reference's <c>dropout1 = 'dropout0'</c> is this set equal to
    /// <see cref="DropoutRate"/>. Must lie in [0, 1).
    /// <para>
    /// <b>For Beginners:</b> This ignores a random share of what each block adds. 0 switches it off.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public double BlockOutputDropoutRate { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the dropout rate on the retrieval weights: the reference implementation's <c>context_dropout</c>.
    /// </summary>
    /// <value>0.38920071545944357 by default, the paper's default TabR-S configuration.</value>
    /// <remarks>
    /// The reference drops the softmax weights over the retrieved neighbours (<c>probs = self.dropout(probs)</c>) before
    /// they weight the values. It drops only inside training steps. Must lie in [0, 1).
    /// <para>
    /// <b>For Beginners:</b> During training this share of the links to similar rows is ignored, so the prediction
    /// doesn't hang on a single neighbor.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.38920071545944357, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public double ContextDropoutRate { get; set; } = 0.38920071545944357;

    /// <summary>
    /// Gets or sets whether the last linear layer of the value MLP <c>T</c> carries a bias.
    /// </summary>
    /// <value><see cref="BiasMode.Never"/> by default, the paper's bias-free output layer.</value>
    /// <remarks>
    /// Gorishniy et al. (2023) define <c>T(.) = LinearWithoutBias(Dropout(ReLU(Linear(.))))</c>, and the reference
    /// <c>yandex-research/tabular-dl-tabr</c> builds it with <c>nn.Linear(d_block, d_main, bias=False)</c>: a bias
    /// there adds one constant to every neighbour's value, which the attention weights (summing to 1) pass straight
    /// into the context. Set <see cref="BiasMode.Always"/> to keep one anyway.
    /// <para>
    /// <b>For Beginners:</b> A bias is a learned constant that is added to a result. Keep the default to get the
    /// paper's network.
    /// </para>
    /// </remarks>
    public BiasMode ValueOutputBiasMode { get; set; } = BiasMode.Never;

    /// <summary>
    /// Gets or sets whether to include target values of retrieved neighbors.
    /// </summary>
    /// <value>True to include neighbor targets; false otherwise. Defaults to true.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When true, the model can directly see what the outputs
    /// were for similar training samples. This helps especially when:
    /// - The relationship between features and target is complex
    /// - There are rare patterns that benefit from direct memory
    ///
    /// During training, leave-one-out ensures we don't use the sample's own target.
    /// </para>
    /// </remarks>
    public bool IncludeNeighborTargets { get; set; } = true;

    /// <summary>
    /// Gets or sets the temperature for retrieval softmax.
    /// </summary>
    /// <value>The temperature, defaulting to 1.0.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Controls how "sharp" the attention to neighbors is:
    /// - Lower temperature (&lt;1): Focus more on the most similar neighbors
    /// - Higher temperature (&gt;1): Spread attention more evenly across neighbors
    /// </para>
    /// </remarks>
    public double RetrievalTemperature { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether to normalize embeddings for retrieval.
    /// </summary>
    /// <value>True to normalize embeddings; false otherwise. Defaults to false.</value>
    /// <remarks>
    /// <para>
    /// Gorishniy et al. (2023) retrieve by the squared L2 distance between unnormalized keys, so the default is
    /// off. Turning it on scales every encoding to unit length before retrieval.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> When on, only the direction of the vectors counts when rows are compared, not their
    /// length.
    /// </para>
    /// </remarks>
    public bool NormalizeEmbeddings { get; set; } = false;

    /// <summary>Gets or sets the learning rate of AdamW.</summary>
    /// <value>0.0003121273641315169 by default, the paper's TabR-S setting.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The size of the steps in which the network learns. If the loss jumps around, lower it.
    /// If the loss hardly falls, raise it.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.0003121273641315169, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public double LearningRate { get; set; } = 0.0003121273641315169;

    /// <summary>Gets or sets the weight decay of AdamW.</summary>
    /// <value>0.0000012260352006404615 by default, the paper's TabR-S setting.</value>
    /// <remarks>
    /// It applies to every weight, biases and normalization included. The authors meant to leave those out, but their code applies it
    /// to all and says so, to keep the published results reproducible.
    /// <para>
    /// <b>For Beginners:</b> This pulls all weights slightly towards 0 in every step, which keeps the network from
    /// memorizing the training rows. 0 switches it off.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1.2260352006404615e-06, Source = "Gorishniy et al. 2024, TabR-S: exp/tabr/adult/default-evaluation/0.toml of the authors' code")]
    public double WeightDecay { get; set; } = 1.2260352006404615e-06;

    /// <summary>
    /// Gets or sets whether a training step encodes the known rows without gradients first, and then only the neighbours it found
    /// with gradients.
    /// </summary>
    /// <value>False by default, as in the authors' code.</value>
    /// <remarks>
    /// The result is the same without dropout and batch normalization in the encoder. Use it when the known rows don't fit in memory.
    /// <para>
    /// <b>For Beginners:</b> Turn this on if training runs out of memory. It gives the same result and takes longer.
    /// </para>
    /// </remarks>
    public bool MemoryEfficient { get; set; }

    /// <summary>Gets or sets how many known rows are encoded at once.</summary>
    /// <value>0 by default: all of them.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Encoding all known rows at once is fastest. If memory runs out, a value such as 1000
    /// encodes them in parts.
    /// </para>
    /// </remarks>
    public int CandidateBatchSize { get; set; }

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        var categorical = TabularColumnLayout.ResolveCategoricalColumns(columnCount, CategoricalColumns, CategoricalCardinalities ?? Array.Empty<int>());
        foreach (int column in BinaryColumns ?? Array.Empty<int>())
            if (column < 0 || column >= columnCount || categorical.Contains(column))
                throw new ArgumentException($"BinaryColumns contains {column}, which is not one of the table's number columns.");
        Require(NumNeighbors, nameof(NumNeighbors));
        Require(EmbeddingDimension, nameof(EmbeddingDimension));
        Require(BlockWidthMultiplier, nameof(BlockWidthMultiplier));
        if ((int)(EmbeddingDimension * BlockWidthMultiplier) < 1)
            throw new ArgumentException("EmbeddingDimension times BlockWidthMultiplier must be at least 1.");
        RequireNonNegative(EncoderNumBlocks, nameof(EncoderNumBlocks));
        RequireNonNegative(PredictorNumBlocks, nameof(PredictorNumBlocks));
        if (MixerNormalization == true && EncoderNumBlocks == 0)
            throw new ArgumentException("MixerNormalization needs at least one encoder block (EncoderNumBlocks).");
        if (!Enum.IsDefined(typeof(TabRNormalization), Normalization)) throw new ArgumentException($"{Normalization} is not a known normalization.");
        if (!Enum.IsDefined(typeof(ActivationFunction), Activation) || Activation == ActivationFunction.Softmax)
            throw new ArgumentException($"{Activation} is not an activation of single values.");
        if (!Enum.IsDefined(typeof(TabRNumericEmbedding), NumericEmbedding))
            throw new ArgumentException($"{NumericEmbedding} is not a known numeric embedding.");
        if (!Enum.IsDefined(typeof(BiasMode), ValueOutputBiasMode)) throw new ArgumentException($"{ValueOutputBiasMode} is not a known bias mode.");
        Require(NumFrequencies, nameof(NumFrequencies));
        Require(FrequencyInitScale, nameof(FrequencyInitScale));
        Require(NumericEmbeddingDimension, nameof(NumericEmbeddingDimension));
        RequireRate(DropoutRate, nameof(DropoutRate));
        RequireRate(BlockOutputDropoutRate, nameof(BlockOutputDropoutRate));
        RequireRate(ContextDropoutRate, nameof(ContextDropoutRate));
        Require(RetrievalTemperature, nameof(RetrievalTemperature));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
        RequireNonNegative(CandidateBatchSize, nameof(CandidateBatchSize));
    }

    /// <summary>Creates a copy of these settings.</summary>
    /// <returns>The copy.</returns>
    public TabROptions<T> Clone() => new(this);
}
