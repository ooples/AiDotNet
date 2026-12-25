using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings shared by the neural networks for tables: which columns hold categories, and how many categories each has.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A table can mix numbers (age, price) with categories (color, country). Write each category as a
/// whole number from 0, name the columns that hold categories, and say how many categories each has. For a table with
/// columns age, color (3 colors), income and size (4 sizes):
/// <code>
/// options.CategoricalColumns = new[] { 1, 3 };
/// options.CategoricalCardinalities = new[] { 3, 4 };
/// </code>
/// A value that isn't one of the categories gives an error that names its row and column.
/// </para>
/// </remarks>
public abstract class TabularNetworkOptions : ModelHyperparameterOptions
{
    /// <summary>Initializes the settings with their defaults: a table of numbers only.</summary>
    protected TabularNetworkOptions()
    {
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    protected TabularNetworkOptions(TabularNetworkOptions other) : base(other)
    {
        CategoricalColumns = other.CategoricalColumns?.ToArray();
        CategoricalCardinalities = other.CategoricalCardinalities?.ToArray();
    }

    /// <summary>
    /// Gets or sets the indexes of the categorical columns, counted from 0.
    /// </summary>
    /// <value>
    /// The column indexes in the order of <see cref="CategoricalCardinalities"/>. Null, the default, means the last columns
    /// of the table, as many as <see cref="CategoricalCardinalities"/> describes.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Count from zero. For example, <c>[1, 3]</c> marks the second and fourth
    /// columns as categories. Give their category counts in the same order. Leave the indexes unset when
    /// the categorical columns come last, or when all columns are numeric.</para>
    /// </remarks>
    public int[]? CategoricalColumns { get; set; }

    /// <summary>
    /// Gets or sets the number of categories of each categorical column.
    /// </summary>
    /// <value>One count per categorical column, or null (the default) when every column is a number.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Pair each count with the corresponding index in
    /// <see cref="CategoricalColumns"/>. For example, <c>[3, 4]</c> allows codes 0 through 2 in the first
    /// categorical column and 0 through 3 in the next. Leave both settings unset for numeric data.</para>
    /// </remarks>
    public int[]? CategoricalCardinalities { get; set; }

    /// <summary>
    /// Checks the settings against a table and throws an error that names the first setting that can't work.
    /// </summary>
    /// <param name="columnCount">The number of columns of the table, numeric and categorical together.</param>
    /// <exception cref="ArgumentException">A setting is out of range or contradicts another one.</exception>
    public virtual void Validate(int columnCount)
    {
        if (columnCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(columnCount), columnCount, "The table must have at least one column.");
        TabularColumnLayout.ResolveCategoricalColumns(columnCount, CategoricalColumns, CategoricalCardinalities ?? Array.Empty<int>());
        if (double.IsNaN(MaxGradNorm) || double.IsInfinity(MaxGradNorm))
            throw new ArgumentOutOfRangeException(nameof(MaxGradNorm), MaxGradNorm,
                "Use a finite positive limit for gradient clipping or a finite nonpositive value to disable it.");
    }

    /// <summary>Throws unless <paramref name="rate"/> is at least 0 and below 1.</summary>
    private protected void RequireRate(double rate, string propertyName) => RequireDecayCoefficient(rate, propertyName);
}
