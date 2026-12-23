using AiDotNet.Agentic.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage;

/// <summary>One message of a conversation: who said it, and its texts and images in order.</summary>
internal sealed record VisualChatTurn<T>(ChatRole Role, IReadOnlyList<VisualChatPart<T>> Parts)
{
    /// <summary>The turn's texts joined.</summary>
    public string Text => string.Concat(Parts.Select(part => part.Text));

    /// <summary>The turn's images in order.</summary>
    public IReadOnlyList<Tensor<T>> Images => Parts.Select(part => part.Image).OfType<Tensor<T>>().ToList();
}

/// <summary>A piece of a message: a text, or an RGB image <c>[3, height, width]</c> with values from 0 to 1.</summary>
internal sealed record VisualChatPart<T>(string? Text, Tensor<T>? Image);

/// <summary>
/// The prompt a model reads, written front to back: text in the model's chat format and, between it, feature rows in the
/// decoder's width that take the place of token embeddings. The rows can come from anything the model encodes: images of any
/// token count, video, point clouds or regions.
/// </summary>
internal sealed class VisualPrompt<T>
{
    private readonly ITokenizer? _tokenizer;
    private readonly int _hidden;
    private readonly List<(int[]? Ids, Tensor<T>? Rows, (int Height, int Width)? Grid)> _parts = new();
    private readonly System.Text.StringBuilder _text = new();
    private readonly Queue<(int Id, string Token, Tensor<T> Rows, (int Height, int Width)? Grid)> _pending = new();
    private readonly List<(int Start, int End)> _answers = new();
    private readonly HashSet<int> _scored = new();
    private int _length;
    private List<int>? _ids;

    /// <param name="tokenizer">The tokenizer; without one the prompt keeps only features and ids and leaves out all text, which
    /// is enough to train on token ids.</param>
    /// <param name="hidden">The decoder's width.</param>
    public VisualPrompt(ITokenizer? tokenizer, int hidden)
    {
        _tokenizer = tokenizer;
        _hidden = hidden;
    }

    /// <summary>Adds text. Neighbouring texts are tokenized as one, and special tokens such as <c>&lt;|im_end|&gt;</c> are
    /// recognized in it, as Hugging Face's chat templates are read. The tokenizer adds none of its own.</summary>
    public VisualPrompt<T> Text(string text)
    {
        if (_tokenizer is not null) _text.Append(text);
        return this;
    }

    /// <summary>Adds an answer of the model with what ends it, such as <c>answer&lt;/s&gt;</c>. It is tokenized with the text around
    /// it; training on a conversation scores its tokens.</summary>
    public VisualPrompt<T> Answer(string text)
    {
        if (_tokenizer is null) return this;
        _answers.Add((_text.Length, _text.Length + text.Length));
        return Text(text);
    }

    /// <summary>Ends the text so far: what follows is tokenized by itself, where the official code does so.</summary>
    public VisualPrompt<T> Break()
    {
        EndText();
        return this;
    }

    /// <summary>Adds one token by its text; an error when the tokenizer does not have it.</summary>
    public VisualPrompt<T> Token(string token)
    {
        if (_tokenizer is null) return this;
        if (!_tokenizer.Vocabulary.ContainsToken(token))
            throw new InvalidOperationException($"The tokenizer has no token '{token}', which this model's prompt needs.");
        return Ids(new[] { _tokenizer.Vocabulary.GetTokenId(token) });
    }

    /// <summary>Adds token ids.</summary>
    public VisualPrompt<T> Ids(IReadOnlyList<int> ids)
    {
        EndText();
        _ids = null;
        if (ids.Count > 0) _parts.Add((ids.ToArray(), null, null));
        _length += ids.Count;
        return this;
    }

    /// <summary>Adds token ids of an answer, which training on a conversation scores.</summary>
    public VisualPrompt<T> AnswerIds(IReadOnlyList<int> ids)
    {
        EndText();
        for (int i = 0; i < ids.Count; i++) _scored.Add(_length + i);
        return Ids(ids);
    }

    /// <summary>Adds feature rows <c>[tokens, hidden]</c> that no token of the published prompt stands for.</summary>
    /// <param name="rows">The rows, on the gradient tape while training.</param>
    /// <param name="grid">Their height and width as a picture, for a decoder whose positions have three axes.</param>
    public VisualPrompt<T> Features(Tensor<T> rows, (int Height, int Width)? grid = null)
    {
        RequireRows(rows, grid);
        EndText();
        AddRows(rows, -1, grid);
        return this;
    }

    /// <summary>
    /// Adds feature rows <c>[tokens, hidden]</c> where the published prompt has a placeholder token such as
    /// <c>&lt;image&gt;</c>. The text around it is tokenized with the placeholder in place, as the official code does, and the
    /// repetition rules see the placeholder once per row.
    /// </summary>
    public VisualPrompt<T> Features(Tensor<T> rows, string placeholder, (int Height, int Width)? grid = null)
    {
        if (_tokenizer is null) return Features(rows, grid);
        RequireRows(rows, grid);
        if (!_tokenizer.Vocabulary.ContainsToken(placeholder))
            throw new InvalidOperationException($"The tokenizer has no token '{placeholder}', which this model's prompt needs.");
        _pending.Enqueue((_tokenizer.Vocabulary.GetTokenId(placeholder), placeholder, rows, grid));
        _text.Append(placeholder);
        return this;
    }

    private void RequireRows(Tensor<T> rows, (int Height, int Width)? grid)
    {
        if (rows.Rank != 2 || rows.Shape[1] != _hidden)
            throw new ArgumentException($"Features must be [tokens, {_hidden}]; got [{string.Join(", ", rows.Shape.ToArray())}].", nameof(rows));
        if (grid is { } size && size.Height * size.Width != rows.Shape[0])
            throw new ArgumentException($"{rows.Shape[0]} features are not a picture of {size.Height} x {size.Width}.", nameof(grid));
    }

    private void AddRows(Tensor<T> rows, int placeholderId, (int Height, int Width)? grid)
    {
        _ids = null;
        _parts.Add((Enumerable.Repeat(placeholderId, rows.Shape[0]).ToArray(), rows, grid));
        _length += rows.Shape[0];
    }

    /// <summary>The ids of every position; a feature row's is its placeholder.</summary>
    public IReadOnlyList<int> AllIds
    {
        get
        {
            EndText();
            return _ids ??= _parts.SelectMany(part => part.Ids ?? Array.Empty<int>()).ToList();
        }
    }

    /// <summary>Whether each position holds a token of an <see cref="Answer"/>.</summary>
    public bool[] Scored
    {
        get
        {
            int length = AllIds.Count;
            return Enumerable.Range(0, length).Select(_scored.Contains).ToArray();
        }
    }

    /// <summary>The number of positions.</summary>
    public int Length => AllIds.Count;

    /// <summary>The images in the prompt, counted as the model added their features.</summary>
    public int Images => _pending.Count + _parts.Count(part => part.Rows is not null);

    /// <summary>
    /// The positions <c>[3, 1, length]</c> in time, height and width (Qwen2-VL's <c>get_rope_index</c>), and the position after
    /// the last: text advances all three together, a picture spans its height and width at one time, and what follows starts
    /// after its longer side. Null positions when no picture has a grid.
    /// </summary>
    /// <param name="following">How many tokens of text to add after the prompt.</param>
    public (int[,,]? Axes, int Next) Positions(int following = 0)
    {
        EndText();
        if (_parts.All(part => part.Grid is null)) return (null, Length + following);
        var axes = new int[3, 1, Length + following];
        int at = 0, next = 0;
        void Text(int count)
        {
            for (int i = 0; i < count; i++, at++, next++) axes[0, 0, at] = axes[1, 0, at] = axes[2, 0, at] = next;
        }
        foreach (var (ids, _, grid) in _parts)
        {
            if (grid is not { } size)
            {
                Text(ids?.Length ?? 0);
                continue;
            }
            for (int row = 0; row < size.Height; row++)
                for (int column = 0; column < size.Width; column++, at++)
                {
                    axes[0, 0, at] = next;
                    axes[1, 0, at] = next + row;
                    axes[2, 0, at] = next + column;
                }
            next += Math.Max(size.Height, size.Width);
        }
        Text(following);
        return (axes, next);
    }

    /// <summary>The whole prompt as embeddings <c>[1, length, hidden]</c>.</summary>
    public Tensor<T> Embed(LlamaNetwork<T> decoder, IEngine engine) => Embed(ids => decoder.Embed(Row(ids)), engine);

    /// <summary>The whole prompt as embeddings <c>[1, length, hidden]</c>.</summary>
    /// <param name="table">The embeddings <c>[1, count, hidden]</c> of token ids.</param>
    /// <param name="engine">The engine to run on.</param>
    public Tensor<T> Embed(Func<IReadOnlyList<int>, Tensor<T>> table, IEngine engine)
    {
        EndText();
        if (Length == 0) throw new ArgumentException("The prompt is empty.");
        var parts = _parts.Select(part => part.Rows is { } rows
            ? engine.Reshape(rows, new[] { 1, rows.Shape[0], _hidden })
            : table(part.Ids ?? Array.Empty<int>())).ToArray();
        return parts.Length == 1 ? parts[0] : engine.TensorConcatenate(parts, 1);
    }

    /// <summary>Ids as one row <c>[1, count]</c>.</summary>
    public static int[,] Row(IReadOnlyList<int> ids)
    {
        var row = new int[1, ids.Count];
        for (int i = 0; i < ids.Count; i++) row[0, i] = ids[i];
        return row;
    }

    private void EndText()
    {
        if (_text.Length == 0 || _tokenizer is null) return;
        string text = _text.ToString();
        List<int> Encode(string part) => _tokenizer.Encode(part, new EncodingOptions { AddSpecialTokens = false }).TokenIds;
        var ids = Encode(text);
        // An answer's tokens begin where the ids stop agreeing with those of the text before it, and end with the text to its end.
        var answered = new HashSet<int>();
        foreach (var (start, end) in _answers)
        {
            var before = start == 0 ? new List<int>() : Encode(text.Substring(0, start));
            int first = 0, last = end == text.Length ? ids.Count : Math.Min(ids.Count, Encode(text.Substring(0, end)).Count);
            while (first < before.Count && first < ids.Count && before[first] == ids[first]) first++;
            for (int i = first; i < last; i++) answered.Add(i);
        }
        _answers.Clear();
        _text.Clear();
        _ids = null;
        var placeholders = new HashSet<int>(_pending.Select(p => p.Id));
        var run = new List<int>();
        void EndRun()
        {
            if (run.Count > 0) _parts.Add((run.ToArray(), null, null));
            _length += run.Count;
            run.Clear();
        }
        int found = ids.Count(placeholders.Contains);
        if (found != _pending.Count)
            throw new ArgumentException(
                $"The text holds {found} image placeholders for {_pending.Count} images. Leave {string.Join(", ", _pending.Select(p => $"'{p.Token}'").Distinct())} out of the messages.");
        for (int i = 0; i < ids.Count; i++)
        {
            int id = ids[i];
            if (!placeholders.Contains(id))
            {
                if (answered.Contains(i)) _scored.Add(_length + run.Count);
                run.Add(id);
                continue;
            }
            EndRun();
            var next = _pending.Dequeue();
            AddRows(next.Rows, id, next.Grid);
        }
        EndRun();
    }
}
