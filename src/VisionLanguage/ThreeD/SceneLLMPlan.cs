using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>What Scene-LLM plans for one step of a task.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
public sealed class SceneLLMPlan<T>
{
    /// <summary>Creates a plan.</summary>
    /// <param name="nextStep">The step to take now.</param>
    /// <param name="observation">What the camera sees.</param>
    /// <param name="scene">The updated scene.</param>
    public SceneLLMPlan(string nextStep, string observation, Tensor<T> scene)
    {
        NextStep = nextStep ?? throw new ArgumentNullException(nameof(nextStep));
        Observation = observation ?? throw new ArgumentNullException(nameof(observation));
        Scene = scene ?? throw new ArgumentNullException(nameof(scene));
    }

    /// <summary>The step to take now, such as "PickupObject knife".</summary>
    public string NextStep { get; }

    /// <summary>What the camera sees, beginning with "I saw".</summary>
    public string Observation { get; }

    /// <summary>The scene with what the camera sees now, as voxels: the scene of the next call.</summary>
    public Tensor<T> Scene { get; }
}
