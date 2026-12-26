using System;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Training;

/// <summary>Keeps an optimizer's state for the way back from a second fit; <see cref="TrainedStateCopy{T}"/> leaves it out.</summary>
internal static class OptimizerStateCopy
{
    /// <summary>The optimizer's state, or null for one that cannot be saved, which then has no checkpoint either.</summary>
    internal static byte[]? Capture(IModelSerializer optimizer)
    {
        try
        {
            using (ModelPersistenceGuard.InternalOperation()) return optimizer.Serialize();
        }
        catch (NotSupportedException ex)
        {
            System.Diagnostics.Trace.TraceInformation(
                $"[AiDotNet] The state of {optimizer.GetType().Name} could not be kept: {ex.Message}");
            return null;
        }
    }

    /// <summary>Puts back what <see cref="Capture"/> returned.</summary>
    internal static void Restore(IModelSerializer optimizer, byte[]? state)
    {
        if (state is null) return;
        using (ModelPersistenceGuard.InternalOperation()) optimizer.Deserialize(state);
    }
}
