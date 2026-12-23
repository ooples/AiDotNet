namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of the TabTransformer risk model.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The risk settings are here; the network's own settings, with your categorical columns, are in
/// <see cref="Network"/>.
/// </para>
/// </remarks>
public class TabTransformerRiskOptions<T> : QuantileRiskOptions<T>
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public TabTransformerRiskOptions()
    {
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public TabTransformerRiskOptions(TabTransformerRiskOptions<T> other) : base(other)
    {
        Network = other.Network.Clone();
    }

    /// <summary>Gets or sets the settings of the network and of its optimizer.</summary>
    /// <value>The paper's defaults.</value>
    public TabTransformerOptions<T> Network { get; set; } = new();

    private protected override TabularNetworkOptions? NetworkSettings => Network;
}
