using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the RadialBasisFunctionNetwork.
/// </summary>
public class RadialBasisFunctionNetworkOptions : NeuralNetworkOptions
{
    /// <summary>
    /// Gets or sets how many radial basis units (centers) the hidden layer has; null derives it as
    /// max(10, (input size + output size) / 2).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Broomhead &amp; Lowe 1988 leave the number of centers to the problem: each center is one prototype
    /// the network measures inputs against. Used only when the architecture supplies no layers of its own.
    /// </para>
    /// <para><b>For Beginners:</b> More centers let the network tell apart more regions of the input
    /// space, at the cost of more parameters.</para>
    /// </remarks>
    public int? NumCenters { get; set; }

    /// <summary>
    /// Initialize the default RBF layer's centers from selected rows of the first training batch. Off by default.
    /// </summary>
    /// <remarks>
    /// <para>When enabled, selected rows can survive verbatim in a saved model or clone. Prediction does not
    /// supply rows. When disabled, the network draws independent unit-normal centers and assumes standardized
    /// inputs. A custom layer stack defines its own initialization.</para>
    /// <para><b>For Beginners:</b> Enable this only if you can share training examples with anyone who receives
    /// the model. Otherwise the starting centers are generated independently of your data.</para>
    /// </remarks>
    public bool UseTrainingExamplesAsCenters { get; set; }
}
