namespace AiDotNet.Models.Options;

/// <summary>
/// Options shared by the synthetic tabular data generators — the GAN, VAE and diffusion models in
/// <c>src/NeuralNetworks/SyntheticData</c> that learn a data distribution and sample new rows from
/// it.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> These models generate believable fake records that look like your real
/// data — useful when the real data cannot be shared. They train two or more networks against each
/// other, which is a less stable process than ordinary supervised training, and that instability is
/// what this class exists to account for.
/// </para>
/// <para>
/// <b>Why this sits between the generators and <see cref="RiskModelOptions{T}"/>.</b> All 21 of
/// these generators declared a gradient-clipping threshold of 5.0, while the twelve tabular
/// <i>prediction</i> models that share <see cref="RiskModelOptions{T}"/> as a base declared 1.0.
/// They were siblings with different values, so neither number could live on the shared parent:
/// putting 5.0 there would have loosened clipping on the twelve, and leaving the inherited 1.0
/// would have tightened it on these 21. The split is exactly the
/// <c>SyntheticData</c> / <c>Tabular</c> folder boundary, so the family is a real one rather than
/// an artefact of the migration.
/// </para>
/// </remarks>
public class SyntheticDataGeneratorOptions<T> : RiskModelOptions<T>
{
    /// <summary>
    /// Initializes a new instance carrying the defaults shared by the synthetic data generators.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Adversarial training produces much larger and spikier gradients than supervised training —
    /// a discriminator that suddenly wins sends a very large signal back to the generator — so
    /// clipping at the library's default of 1.0 would cap ordinary updates rather than only the
    /// destructive ones. 5.0 is the value every one of these models already used, preserved here
    /// so behaviour is unchanged.
    /// </para>
    /// </remarks>
    public SyntheticDataGeneratorOptions()
    {
        MaxGradNorm = 5.0;
    }

    /// <summary>Initializes a new instance by copying every setting of another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    protected SyntheticDataGeneratorOptions(SyntheticDataGeneratorOptions<T> other) : base(other)
    {
        Columns = other.Columns?.Select(column => column.Clone()).ToList();
    }

    /// <summary>
    /// The columns of the table that <c>AiModelBuilder.Build(table)</c> gives the generator, in order: which hold numbers and
    /// which hold categories.
    /// </summary>
    /// <value>
    /// Null (the default) reads the types from the data: a column with exactly two different values is a category, every other
    /// column is a continuous number.
    /// </value>
    /// <remarks>
    /// <para>
    /// The number of columns must be that of the table, or the build ends with an error. After the build, the generator's
    /// <c>Columns</c> property shows the types it used, so it also tells which columns became categories because they hold
    /// exactly two values. A direct call of <c>Fit(table, columns)</c> names the columns itself and
    /// doesn't read this option.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A computer can't tell whether 1, 2 and 3 are amounts or codes for, say, three cities. List your
    /// columns here when one with more than two values is a category, when a column holds whole numbers only, or when one with
    /// two values is an amount after all.
    /// </para>
    /// <para>
    /// Example: see what was detected, then name the types yourself.
    /// <code>
    /// foreach (var column in generator.Columns)
    ///     Console.WriteLine($"{column.Name}: {column.DataType}");   // column_2: Categorical, because it holds only 0 and 1
    ///
    /// options.Columns = new[]
    /// {
    ///     new ColumnMetadata("amount", ColumnDataType.Continuous),
    ///     new ColumnMetadata("city", ColumnDataType.Categorical, new[] { "1", "2", "3" }),
    ///     new ColumnMetadata("dose", ColumnDataType.Continuous),
    /// };
    /// </code>
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("The column types describe the table a build fits, not the network a constructor builds; GeneratorBuilderTests fits the same table with and without them.", ModelType = typeof(AiDotNet.NeuralNetworks.SyntheticData.NeuralSyntheticTabularGeneratorBase<>))]
    public IReadOnlyList<AiDotNet.NeuralNetworks.SyntheticData.ColumnMetadata>? Columns { get; set; }
}
