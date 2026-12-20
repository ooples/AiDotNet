namespace AiDotNet.Interfaces;

/// <summary>
/// An attention-block decorator that can put an equivalent of itself around another block, so a cloned network can
/// carry the same decorated topology as its source.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// A clone is rebuilt from its constructor arguments, and a decoration applied after construction is not one of
/// them: without this a decorated predictor's clone came back undecorated and predicted without its adapters.
/// </remarks>
internal interface IReplayableAttentionBlockDecorator<T> : IAttentionBlockDecorator<T>
{
    /// <summary>
    /// Returns an independent decorator with this one's configuration and its own state (whatever the wrapped
    /// block's parameter surface does not carry) wrapped around <paramref name="inner"/>.
    /// </summary>
    /// <param name="inner">The clone's own block for the slot this decorator occupies in the source.</param>
    ILayer<T> WrapLike(ILayer<T> inner);
}
