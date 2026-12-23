namespace AiDotNet.ReinforcementLearning.Training;

/// <summary>An agent that several workers can train at the same time.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal interface IParallelAgent<T>
{
    /// <summary>The number of workers to run.</summary>
    int Workers { get; }

    /// <summary>Held while the shared weights change; hold it to read them.</summary>
    object SharedLock { get; }

    /// <summary>Creates the agent worker number <paramref name="index"/> plays with; its updates go to the shared weights.</summary>
    IRLAgent<T> CreateWorker(int index);
}
