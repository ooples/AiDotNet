using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// A sample of LEO-VL's post-training, SceneDPO (Huang et al. 2025, section III-D): a question with a good and a bad answer, and
/// a scene the good answer does not belong to. Hand a list of them to <c>AiModelBuilder.Build(samples)</c>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <param name="Scene">The scene the question is about, as <see cref="LEOVL{T}"/> reads it.</param>
/// <param name="NegativeScene">Another scene.</param>
/// <param name="Question">The question.</param>
/// <param name="Answer">The answer the model should prefer.</param>
/// <param name="NegativeAnswer">The answer it should not give.</param>
/// <remarks><b>For Beginners:</b> The model learns to prefer the right answer to a wrong one, and to give it only when the scene
/// supports it.</remarks>
public sealed record LEOVLPreference<T>(Tensor<T> Scene, Tensor<T> NegativeScene, string Question, string Answer, string NegativeAnswer);
