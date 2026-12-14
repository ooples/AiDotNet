using System.IO;

namespace AiDotNet.Interfaces;

/// <summary>
/// A model whose serialized form is written to and read from a stream, so its size is not capped by the 2 GB
/// a single byte array can hold.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="IModelSerializer.Serialize"/> returns one <c>byte[]</c>. A foundation-scale network or diffusion
/// stack writes several gigabytes of weights, which no single .NET array holds, so for those models the array
/// API cannot work. The stream methods here write and read the identical payload without ever building it in
/// memory; <see cref="IModelSerializer.SaveModel"/> and <see cref="IModelSerializer.LoadModel"/> use them, and
/// <c>ModelLoader.Load</c> streams any unencrypted file for a model that implements this interface.
/// </para>
/// <para><b>For Beginners:</b> for a very large model, save to a file (or any stream) instead of asking for
/// the bytes; the bytes would not fit in memory as one block.</para>
/// </remarks>
public interface IStreamingModelSerializer : IModelSerializer
{
    /// <summary>
    /// Writes the same payload <see cref="IModelSerializer.Serialize"/> returns, at the stream's current position.
    /// </summary>
    /// <param name="destination">A writable stream. It is not closed.</param>
    void Serialize(Stream destination);

    /// <summary>
    /// Restores the model from a stream holding exactly one payload written by <see cref="Serialize(Stream)"/>
    /// or <see cref="IModelSerializer.Serialize"/>.
    /// </summary>
    /// <param name="source">
    /// A readable, seekable stream whose whole length is the payload (its declared-state trailer is found
    /// from the end). It is not closed.
    /// </param>
    void Deserialize(Stream source);
}
