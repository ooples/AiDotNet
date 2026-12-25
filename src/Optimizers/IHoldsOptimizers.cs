namespace AiDotNet.Optimizers;

/// <summary>
/// An object a network trains through that keeps the optimizers itself. A network's file names their schedules, so the
/// network has to find them: its own fields hold only this object.
/// </summary>
internal interface IHoldsOptimizers
{
}
