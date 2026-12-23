namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// An image encoder that works on patches and lets a self-supervised method hide some of them, as MAE and iBOT do.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> MAE and iBOT cover parts of an image and make the network guess them. For that they must reach
/// between the steps of the encoder: cut the image into patches, add each patch's position, then run the network on the patches
/// that remain. <see cref="SelfSupervisedVisionTransformer{T}"/> implements these steps; implement them yourself to pretrain a
/// network of your own.</para>
/// </remarks>
public interface IPatchEncoder<T> : INeuralNetwork<T>
{
    /// <summary>Gets the side of a square patch in pixels.</summary>
    int PatchSize { get; }

    /// <summary>Gets the number of image channels.</summary>
    int Channels { get; }

    /// <summary>Gets the width of a token.</summary>
    int EmbeddingDimension { get; }

    /// <summary>Turns images <c>[B, C, H, W]</c> into one token per patch, <c>[B, N, E]</c>, row by row and without positions.</summary>
    /// <param name="images">The images.</param>
    Tensor<T> EmbedPatches(Tensor<T> images);

    /// <summary>Adds the position of every patch to its token.</summary>
    /// <param name="tokens">The tokens of all patches, <c>[B, rows * columns, E]</c>.</param>
    /// <param name="rows">Rows of patches in the image.</param>
    /// <param name="columns">Columns of patches in the image.</param>
    Tensor<T> AddPositions(Tensor<T> tokens, int rows, int columns);

    /// <summary>
    /// Runs the network on any number of positioned tokens <c>[B, n, E]</c> and returns <c>[B, 1 + n, E]</c>, the class token
    /// first.
    /// </summary>
    /// <param name="tokens">The tokens, positions included.</param>
    Tensor<T> EncodeTokens(Tensor<T> tokens);
}
