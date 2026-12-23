using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>A model that answers questions about images or video frames in text.</summary>
/// <remarks><b>For Beginners:</b> Give it one or more pictures and a question such as "What is the man holding?", and it
/// writes the answer. A trained <c>AiModelResult</c> offers the same through <c>AnswerQuestion</c>.</remarks>
/// <typeparam name="T">The numeric type.</typeparam>
public interface IVisualQuestionAnswerer<T>
{
    /// <summary>Answers a question about the images.</summary>
    /// <param name="images">RGB images <c>[3, height, width]</c> with values from 0 to 1; for a video model its frames in order.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="options">How to write the answer; null keeps the model's published settings.</param>
    /// <returns>The answer.</returns>
    string Answer(IReadOnlyList<Tensor<T>> images, string question, TextGenerationOptions? options = null);

    /// <summary>Several different answers to a question, best or first drawn first.</summary>
    /// <param name="images">RGB images <c>[3, height, width]</c> with values from 0 to 1; for a video model its frames in order.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="count">How many answers. Needs drawing at random, or at least as many beams.</param>
    /// <param name="options">How to write the answers; null keeps the model's published settings.</param>
    /// <returns>The answers with their probabilities.</returns>
    IReadOnlyList<GeneratedText> AnswerAlternatives(
        IReadOnlyList<Tensor<T>> images, string question, int count, TextGenerationOptions? options = null);
}
