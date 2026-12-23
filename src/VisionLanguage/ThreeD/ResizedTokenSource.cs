using AiDotNet.Agentic.Models.Local;
using AiDotNet.ModelLoading;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// A published language model whose vocabulary a model extends (Hugging Face's <c>resize_token_embeddings</c>): the token table
/// and the head keep their published rows, and the rows after them come from the initializer.
/// </summary>
internal sealed class ResizedTokenSource : TorchTensorSource
{
    private readonly TorchTensorSource _published, _initial;
    private readonly HashSet<string> _tables;
    private readonly int _publishedRows;

    public ResizedTokenSource(TorchTensorSource published, TorchTensorSource initial, int publishedRows, params string[] tables)
    {
        _published = published;
        _initial = initial;
        _publishedRows = publishedRows;
        _tables = new HashSet<string>(tables);
    }

    protected override string Description => "the published language model";

    public override bool Contains(string name) => _published.Contains(name) || _initial.Contains(name);

    protected override long Decode(string name, int[] shape, SafetensorsFile.DecodedChunk sink)
    {
        // What the published model lacks, its LoRA branches, is new too.
        if (!_published.Contains(name)) return _initial.ReadChunks(name, shape, sink);
        if (!_tables.Contains(name) || shape[0] == _publishedRows) return _published.ReadChunks(name, shape, sink);
        int[] Rows(int count) => new[] { count }.Concat(shape.Skip(1)).ToArray();
        long stored = _published.ReadChunks(name, Rows(_publishedRows), sink);
        return stored + _initial.ReadChunks(name, Rows(shape[0] - _publishedRows),
            (start, values) => sink(checked((int)stored) + start, values));
    }
}
