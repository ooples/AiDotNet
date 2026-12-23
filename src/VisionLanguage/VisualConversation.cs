namespace AiDotNet.VisionLanguage;

/// <summary>One question and its answer in a conversation about an image or another visual input.</summary>
/// <param name="Question">What the user says.</param>
/// <param name="Answer">What the model should answer.</param>
public sealed record VisualConversationTurn(string Question, string Answer);

/// <summary>
/// A training sample of a chat model that sees: one visual input and a conversation about it. Hand a list of them to
/// <c>AiModelBuilder.Build(samples)</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="Input">What the conversation is about, in the form the model reads (for <see cref="ThreeD.PointLLM{T}"/> a
/// point cloud <c>[points, channels]</c>).</param>
/// <param name="Turns">The conversation, in order. Only the answers are scored.</param>
/// <remarks>
/// <para><b>For Beginners:</b> For example, a scanned chair with the question "What is this?" and the answer "A wooden
/// chair."</para>
/// </remarks>
public sealed record VisualConversation<T>(Tensor<T> Input, IReadOnlyList<VisualConversationTurn> Turns);
