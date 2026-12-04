namespace AiDotNet.Tests.Helpers;

/// <summary>
/// The setup every source-generated test class runs in its constructor, before its model factory is called.
/// </summary>
public static class GeneratedTestContext
{
    /// <summary>
    /// The peak learning rate generated tests train with in place of each model's paper rate (Adam's customary default).
    /// The invariants train tiny fixtures at batch 1 for a few steps, where a rate tuned for a paper's full-size run either
    /// diverges or barely moves; paper rates themselves are checked by the recipe tests, which are not generated.
    /// </summary>
    public const double TrainingLearningRate = 1e-3;

    /// <summary>Records the test class (see <see cref="GeneratedTestTrace"/>) and sets the generated-test learning rate.</summary>
    public static void Enter(Type testType)
    {
        GeneratedTestTrace.Record(testType);
        // xUnit constructs the test class and invokes the test method in the same async flow, so this reaches every
        // model the test builds, and ends with the test.
        AiDotNet.Optimizers.PaperOptimizerFactory.UseLearningRateInCurrentFlow(TrainingLearningRate);
    }
}
