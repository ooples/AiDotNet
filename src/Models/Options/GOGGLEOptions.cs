namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for GOGGLE (Generative mOdelling for tabular data by learninG
/// reLational structurE), a graph-based VAE that learns feature dependency structure
/// for generating realistic tabular data.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// GOGGLE combines a VAE with a graph neural network (GNN) to learn and exploit
/// feature dependencies:
/// - <b>Structure learning</b>: Learns a soft adjacency matrix representing feature dependencies
/// - <b>Encoder</b>: An MLP that gives every column its latent values
/// - <b>GNN decoder</b>: Uses message passing on the learned graph to decode the columns
/// - <b>VAE framework</b>: Generates data through a latent space with reparameterization
/// - <b>Structure loss</b>: Regularizes the learned graph for sparsity
/// </para>
/// <para>
/// <b>For Beginners:</b> GOGGLE discovers which features depend on each other and uses
/// this knowledge to generate better data:
///
/// 1. Learns a "dependency map" — e.g., "Income depends on Education and Age"
/// 2. Features that are connected share information through graph neural networks
/// 3. This produces data where feature relationships are more realistic
///
/// Example:
/// <code>
/// var options = new GOGGLEOptions&lt;double&gt;
/// {
///     HiddenDimension = 64,
///     NumGNNLayers = 2,
///     Epochs = 1000
/// };
/// var goggle = new GOGGLEGenerator&lt;double&gt;(options);
/// </code>
/// </para>
/// <para>
/// Reference: "GOGGLE: Generative Modelling for Tabular Data by Learning Relational Structure"
/// (Liu et al., ICLR 2023)
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Liu et al. 2023 (GOGGLE): authors' recipe does not apply global gradient norm clipping")]
public class GOGGLEOptions<T> : SyntheticDataGeneratorOptions<T>
{
    /// <summary>
    /// Creates the options with the defaults of the authors' release.
    /// </summary>
    public GOGGLEOptions()
    {
        // The authors train without gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>
    /// Gets or sets the number of latent values of each column.
    /// </summary>
    /// <value>Latent values per column, defaulting to 1 as in the authors' release.</value>
    [AiDotNet.Attributes.PaperDefault(1, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public int LatentDimension { get; set; } = 1;

    /// <summary>
    /// Gets or sets the number of graph convolutions of the decoder.
    /// </summary>
    /// <value>Number of GNN layers, defaulting to 2.</value>
    [AiDotNet.Attributes.PaperDefault(2, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public int NumGNNLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets the width of the encoder's hidden layer and of the decoder's node inputs.
    /// </summary>
    /// <value>Hidden dimension, defaulting to 64. Each graph convolution but the last halves it.</value>
    [AiDotNet.Attributes.PaperDefault(64, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public int HiddenDimension { get; set; } = 64;

    /// <summary>
    /// Gets or sets the weight for the KL divergence loss term.
    /// </summary>
    /// <value>KL weight, defaulting to 0.1.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This controls the balance between reconstruction quality and
    /// regularity of the latent space. Lower values prioritize reconstruction;
    /// higher values produce a smoother latent space.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public double KLWeight { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the weight of a penalty on cycles in the learned graph.
    /// </summary>
    /// <value>Structure loss weight, defaulting to 0: the authors' loss has no such term.</value>
    public double StructureWeight { get; set; }

    /// <summary>
    /// Gets or sets the sparsity regularization for the adjacency matrix.
    /// </summary>
    /// <value>The weight of the graph's mean edge weight, defaulting to 0.1.</value>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public double SparsityWeight { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the training batch size.
    /// </summary>
    /// <value>The batch size, defaulting to 32.</value>
    [AiDotNet.Attributes.PaperDefault(32, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets the largest number of training epochs. Training stops earlier when the held-out rows are not
    /// reconstructed better for 50 epochs.
    /// </summary>
    /// <value>Number of epochs, defaulting to 1000.</value>
    [AiDotNet.Attributes.PaperDefault(1000, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public int Epochs { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the learning rate.
    /// </summary>
    /// <value>The learning rate, defaulting to 5e-3.</value>
    [AiDotNet.Attributes.PaperDefault(5e-3, Source = "Liu et al. 2023; the defaults of the authors' release (GoggleModel)")]
    public double LearningRate { get; set; } = 5e-3;

    /// <summary>
    /// Gets or sets the number of modes of CTGAN's mode-specific encoding, or 0 to scale the columns instead.
    /// </summary>
    /// <value>
    /// Defaults to 0: every column, categorical ones by their category numbers, is scaled to mean 0 and deviation 1 and is
    /// one node of the graph, as the authors do. With modes, every encoded value is a node.
    /// </value>
    public int VGMModes { get; set; }
}
