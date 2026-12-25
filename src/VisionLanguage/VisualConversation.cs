namespace AiDotNet.VisionLanguage;

/// <summary>One question and its answer in a conversation about images or other visual inputs.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="Question">What the user says.</param>
/// <param name="Answer">What the model should answer.</param>
/// <param name="Inputs">What the user shows with this question, in the form the model reads (images, or for
/// <see cref="ThreeD.PointLLM{T}"/> one point cloud <c>[points, channels]</c>); null for a turn of text alone.</param>
public sealed record VisualConversationTurn<T>(string Question, string Answer, IReadOnlyList<Tensor<T>>? Inputs = null);

/// <summary>
/// A training sample of a chat model that sees: a conversation about visual inputs. Hand a list of them to
/// <c>AiModelBuilder.Build(samples)</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="Turns">The conversation, in order, each turn with the inputs shown in it. Only the answers are scored.</param>
/// <remarks>
/// <para><b>For Beginners:</b> For example, a scanned chair with the question "What is this?" and the answer "A wooden
/// chair."</para>
/// </remarks>
public sealed record VisualConversation<T>(IReadOnlyList<VisualConversationTurn<T>> Turns);
