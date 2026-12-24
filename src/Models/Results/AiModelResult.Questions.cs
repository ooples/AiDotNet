using AiDotNet.Agentic.Models;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Models.Results;

public partial class AiModelResult<T, TInput, TOutput>
{
    /// <summary>Answers a question about an image with the model's default generation settings.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> with values from 0 to 1.</param>
    /// <param name="question">The question or instruction.</param>
    /// <returns>The answer.</returns>
    public string AnswerQuestion(Tensor<T> image, string question) =>
        AnswerQuestion(image, question, options: null);

    /// <summary>Answers a question about an image with the trained model.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> with values from 0 to 1.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="options">How to write the answer; null keeps the model's published settings.</param>
    /// <returns>The answer.</returns>
    /// <exception cref="InvalidOperationException">The model does not answer questions about images.</exception>
    /// <remarks><b>For Beginners:</b> Ask in plain words, for example "How many people are in the picture?".</remarks>
    public string AnswerQuestion(Tensor<T> image, string question, TextGenerationOptions? options) =>
        QuestionAnswerer().Answer(One(image), question, options);

    /// <summary>Answers a question about a video, or about several images, with the model's default generation settings.</summary>
    /// <param name="frames">RGB frames or images <c>[3, height, width]</c> with values from 0 to 1, in order.</param>
    /// <param name="question">The question or instruction.</param>
    /// <returns>The answer.</returns>
    public string AnswerQuestion(IReadOnlyList<Tensor<T>> frames, string question) =>
        AnswerQuestion(frames, question, options: null);

    /// <summary>Answers a question about a video, or about several images, with the trained model.</summary>
    /// <param name="frames">RGB frames or images <c>[3, height, width]</c> with values from 0 to 1, in order.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="options">How to write the answer; null keeps the model's published settings.</param>
    /// <returns>The answer.</returns>
    /// <exception cref="InvalidOperationException">The model does not answer questions about images.</exception>
    public string AnswerQuestion(IReadOnlyList<Tensor<T>> frames, string question, TextGenerationOptions? options) =>
        QuestionAnswerer().Answer(frames, question, options);

    /// <summary>Gives several different answers to a question about an image, using the model's default generation settings.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> with values from 0 to 1.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="count">How many answers.</param>
    /// <returns>The generated answers and their probabilities.</returns>
    public IReadOnlyList<GeneratedText> AnswerQuestionAlternatives(Tensor<T> image, string question, int count) =>
        AnswerQuestionAlternatives(image, question, count, options: null);

    /// <summary>Gives several different answers to a question about an image, each with its probability.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> with values from 0 to 1.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="count">How many answers.</param>
    /// <param name="options">How to write them. Needs sampling, or a beam count of at least <paramref name="count"/>.</param>
    /// <returns>The answers: best first with beam search, otherwise in the order drawn.</returns>
    public IReadOnlyList<GeneratedText> AnswerQuestionAlternatives(
        Tensor<T> image, string question, int count, TextGenerationOptions? options) =>
        QuestionAnswerer().AnswerAlternatives(One(image), question, count, options);

    /// <summary>Gives several different answers to a question about a video or several images, using the model's default generation settings.</summary>
    /// <param name="frames">RGB frames or images <c>[3, height, width]</c> with values from 0 to 1, in order.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="count">How many answers.</param>
    /// <returns>The generated answers and their probabilities.</returns>
    public IReadOnlyList<GeneratedText> AnswerQuestionAlternatives(IReadOnlyList<Tensor<T>> frames, string question, int count) =>
        AnswerQuestionAlternatives(frames, question, count, options: null);

    /// <summary>Gives several different answers to a question about a video or several images, each with its probability.</summary>
    /// <param name="frames">RGB frames or images <c>[3, height, width]</c> with values from 0 to 1, in order.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="count">How many answers.</param>
    /// <param name="options">How to write them. Needs sampling, or a beam count of at least <paramref name="count"/>.</param>
    /// <returns>The answers: best first with beam search, otherwise in the order drawn.</returns>
    public IReadOnlyList<GeneratedText> AnswerQuestionAlternatives(
        IReadOnlyList<Tensor<T>> frames, string question, int count, TextGenerationOptions? options) =>
        QuestionAnswerer().AnswerAlternatives(frames, question, count, options);

    /// <summary>The trained model as a chat client, for conversations, streaming and agents.</summary>
    /// <returns>The model's chat interface; messages can contain images when the model reads them.</returns>
    /// <exception cref="InvalidOperationException">The model does not chat.</exception>
    public IChatClient<T> AsChatClient() => Model as IChatClient<T>
        ?? throw new InvalidOperationException($"{ModelName()} does not chat: it is not a model that implements IChatClient.");

    private IVisualQuestionAnswerer<T> QuestionAnswerer() => Model as IVisualQuestionAnswerer<T>
        ?? throw new InvalidOperationException(
            $"{ModelName()} does not answer questions about images. Configure a model that implements IVisualQuestionAnswerer.");

    private string ModelName() => Model is null ? "The result has no model, so it" : Model.GetType().Name.Split('`')[0];

    private static Tensor<T>[] One(Tensor<T> image) => new[] { image ?? throw new ArgumentNullException(nameof(image)) };
}
